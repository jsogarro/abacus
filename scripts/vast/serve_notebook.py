#!/usr/bin/env python3
"""Serve or run the staged Abacus notebook, launch hardened GPU containers, run H4/canary checks, and manage per-GPU MPS daemons."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

SOURCE_SHA = re.compile(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}")
IMAGE_NAME = re.compile(r"abacus-gpu:[A-Za-z0-9._-]{1,128}")
IMAGE_ID = re.compile(r"sha256:[a-fA-F0-9]{64}")


class NotebookError(ValueError):
    """The staged runtime is not safe to serve."""


def runtime_for(root: Path) -> tuple[Path, str, str]:
    shared = root / "shared" / "current"
    marker = shared / ".abacus-source-sha"
    if not shared.is_dir() or not marker.is_file() or marker.is_symlink():
        raise NotebookError("run scripts/vast/setup.sh before serving the notebook")
    source_sha = marker.read_text(encoding="utf-8").strip()
    if not SOURCE_SHA.fullmatch(source_sha):
        raise NotebookError("staged source marker is invalid")
    if shared.resolve() != (root / "releases" / source_sha).resolve():
        raise NotebookError("shared source is not the pinned release")
    output = root / "outputs"
    if not output.is_dir() or output.is_symlink():
        raise NotebookError("persistent output directory is unavailable")
    matches: list[tuple[str, str]] = []
    for path in (root / "provenance").glob("runtime-*.json"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            continue
        if not isinstance(value, dict) or value.get("source_sha") != source_sha:
            continue
        name, image_id = value.get("runtime_image"), value.get("runtime_image_id")
        if isinstance(name, str) and isinstance(image_id, str) and IMAGE_NAME.fullmatch(name) and IMAGE_ID.fullmatch(image_id):
            matches.append((name, image_id))
    unique = set(matches)
    if len(unique) != 1:
        raise NotebookError("expected exactly one pinned GPU runtime for the staged source")
    name, image_id = unique.pop()
    return shared.resolve(), name, image_id


NOTEBOOK = "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
CONTAINER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
FORWARDED_PREFIX = "ABACUS_6A_"
FORWARDED_VARS = (
    "ABACUS_BENCH_ROOT",
    "ABACUS_PHASE3_BUNDLE",
    "ABACUS_WORKER_GPUS",
    "ABACUS_MPS_PIPE_PREFIX",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
DEFAULT_OMP_NUM_THREADS = "1"
MPS_PIPE_PREFIX = "/tmp/nvidia-mps-"  # noqa: S108  # NVIDIA documented MPS pipe directory inside container
MPS_LOG_PREFIX = "/tmp/nvidia-mps-log-"  # noqa: S108  # NVIDIA documented MPS log directory inside container
MPS_START_WAIT_SECONDS = 30
CUDA_DEVICE_ORDER = "PCI_BUS_ID"
DEV_DIR = Path("/dev")
NVIDIA_DEVICE = re.compile(r"^nvidia(?:\d+|ctl|-uvm|-uvm-tools|-modeset)$")
GPU_NODE = re.compile(r"^/dev/nvidia(\d+)$")
CANARY_INTERVAL_SECONDS = 300
SUBCOMMANDS = ("h4-proof", "canary", "mps-start", "mps-stop", "mps-check", "launch")


def _validate_container_name(container_name: str) -> str:
    if not CONTAINER_NAME.fullmatch(container_name):
        raise NotebookError("container name must be 1-128 letters, digits, dots, underscores, or hyphens")
    return container_name


def _validate_gpu_count(gpu_count: int) -> int:
    if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 1:
        raise NotebookError(f"gpu count must be a positive integer, not {gpu_count!r}")
    return gpu_count


def nvidia_devices(dev_dir: Path | None = None) -> list[str]:
    """Return every existing /dev/nvidia* node to pass via --device alongside --gpus all."""
    directory = DEV_DIR if dev_dir is None else dev_dir
    try:
        entries = list(directory.iterdir())
    except OSError:
        return []
    matched = [
        entry.name
        for entry in entries
        if NVIDIA_DEVICE.fullmatch(entry.name) and not entry.is_dir()
    ]
    matched.sort(key=lambda name: (0, int(name[6:])) if name[6:].isdigit() else (1, name))
    return [f"/dev/{name}" for name in matched]


def _parse_worker_gpus(raw: str) -> list[str]:
    ids: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token or not (token.isascii() and token.isdigit()):
            raise NotebookError(f"ABACUS_WORKER_GPUS entry {part!r} must be a non-negative integer GPU id")
        ids.append(token)
    if not ids:
        raise NotebookError("ABACUS_WORKER_GPUS must list at least one GPU id")
    return ids


def default_worker_gpus(dev_dir: Path | None = None) -> list[str]:
    """Return GPU ids 0..N-1 from existing /dev/nvidia<N> nodes."""
    ids: list[str] = []
    for path in nvidia_devices(dev_dir):
        match = GPU_NODE.fullmatch(path)
        if match is not None:
            ids.append(match.group(1))
    return ids


def forwarded_settings() -> dict[str, str]:
    """The notebook's ABACUS_6A_* run switches and approved runtime env vars; nothing else reaches the container."""
    allowed = set(FORWARDED_VARS)
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(FORWARDED_PREFIX) or (k in allowed and v != "")
    }


def _runtime_env_args(
    *,
    include_6a: bool = False,
    mps: bool = False,
    auto_worker_gpus: bool = False,
    dev_dir: Path | None = None,
) -> list[str]:
    env: dict[str, str] = {}
    for key in FORWARDED_VARS:
        value = os.environ.get(key, "")
        if value:
            env[key] = value
    env.setdefault("OMP_NUM_THREADS", DEFAULT_OMP_NUM_THREADS)
    if mps:
        caller_prefix = env.get("ABACUS_MPS_PIPE_PREFIX")
        if caller_prefix is not None and caller_prefix != MPS_PIPE_PREFIX:
            raise NotebookError(
                f"ABACUS_MPS_PIPE_PREFIX={caller_prefix!r} does not match MPS daemon pipe prefix {MPS_PIPE_PREFIX!r}"
            )
        env["ABACUS_MPS_PIPE_PREFIX"] = MPS_PIPE_PREFIX
    elif "ABACUS_MPS_PIPE_PREFIX" in env:
        raise NotebookError(
            "ABACUS_MPS_PIPE_PREFIX is set without --mps; pass --mps or unset ABACUS_MPS_PIPE_PREFIX"
        )
    if mps or auto_worker_gpus:
        if "ABACUS_WORKER_GPUS" in env:
            env["ABACUS_WORKER_GPUS"] = ",".join(_parse_worker_gpus(env["ABACUS_WORKER_GPUS"]))
        else:
            detected = default_worker_gpus(dev_dir)
            if detected:
                env["ABACUS_WORKER_GPUS"] = ",".join(detected)
    if include_6a:
        env.update({
            key: value
            for key, value in sorted(os.environ.items())
            if key.startswith(FORWARDED_PREFIX)
        })
    return [arg for k, v in sorted(env.items()) for arg in ("--env", f"{k}={v}")]


def _container_prefix(  # noqa: PLR0913  # keyword-only container launch options
    root: Path,
    *,
    container_name: str,
    detach: bool = True,
    include_6a: bool = False,
    mps: bool = False,
    auto_worker_gpus: bool = False,
    dev_dir: Path | None = None,
) -> tuple[list[str], str]:
    _validate_container_name(container_name)
    source, image, expected_id = runtime_for(root)
    inspected = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        check=False, capture_output=True, text=True, timeout=30,
    )
    if inspected.returncode != 0 or inspected.stdout.strip() != expected_id:
        raise NotebookError("GPU runtime image does not match pinned provenance")
    # /work is a release export without .git, so the notebook cannot ask git for its commit.
    # source.name is a SHA already validated by runtime_for (SOURCE_SHA).
    commit_env = ["--env", f"ABACUS_CODE_COMMIT={source.name.lower()}"] if len(source.name) == 40 else []
    detach_args = ["--detach"] if detach else []
    # Explicit --device nodes survive a systemd daemon-reload cgroup device reset on cgroup v2.
    device_args = [arg for path in nvidia_devices(dev_dir) for arg in ("--device", path)]
    runtime_env = _runtime_env_args(
        include_6a=include_6a, mps=mps, auto_worker_gpus=auto_worker_gpus, dev_dir=dev_dir,
    )
    prefix = [
        "docker", "run", *detach_args, "--name", container_name,
        "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
        "--gpus", "all", *device_args,
        "--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp",
        "--env", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "--env", "PYTORCH_NVML_BASED_CUDA_CHECK=1",
        *commit_env, *runtime_env,
        # HOME is /tmp, so a read-only root with a tmpfs /tmp is enough for Jupyter and the kernel.
        "--read-only", "--tmpfs", "/tmp",
        "--mount", f"type=bind,source={source},target=/work,readonly",
        "--mount", f"type=bind,source={root / 'outputs'},target=/outputs",
        "--workdir", "/work",
    ]
    return prefix, image


def _remove_stale_container(container_name: str) -> None:
    # Non-force `docker rm` drops an exited container of the same name without touching a live one.
    subprocess.run(
        ["docker", "rm", container_name],
        check=False, capture_output=True, text=True, timeout=30,
    )


def docker_command(root: Path, port: int, *, detach: bool = False, dev_dir: Path | None = None) -> list[str]:
    if port < 1024 or port > 65535:
        raise NotebookError("port must be between 1024 and 65535")
    prefix, image = _container_prefix(
        root, container_name=f"abacus-jupyter-{port}", detach=detach, include_6a=False, dev_dir=dev_dir,
    )
    return [
        *prefix, "--publish", f"127.0.0.1:{port}:8888", image, "python", "-m", "jupyterlab",
        "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/work",
    ]


def mps_entry_script(
    run_name: str,
    *,
    pipe_prefix: str = MPS_PIPE_PREFIX,
    log_prefix: str = MPS_LOG_PREFIX,
    wait_seconds: int = MPS_START_WAIT_SECONDS,
) -> str:
    """POSIX sh entry that starts one MPS daemon per GPU, waits for control sockets, runs the notebook, and stops daemons."""
    if not RUN_NAME.fullmatch(run_name):
        raise NotebookError("run name must be 1-64 letters, digits, dots, underscores, or hyphens")
    if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, int) or wait_seconds < 0:
        raise NotebookError(f"wait_seconds must be a non-negative integer, not {wait_seconds!r}")
    out_nb = shlex.quote(f"/outputs/{run_name}/{Path(NOTEBOOK).name}")
    out_log = shlex.quote(f"/outputs/{run_name}/notebook.log")
    nb_arg = shlex.quote(NOTEBOOK)
    # Run the notebook runner as a child rather than `exec` so the shell's EXIT/INT/TERM
    # traps can forward signals and still send `quit` to every per-GPU MPS daemon on exit.
    return (
        "set -eu\n"
        f"export CUDA_DEVICE_ORDER={CUDA_DEVICE_ORDER}\n"
        f"PREFIX=\"${{ABACUS_MPS_PIPE_PREFIX:-{pipe_prefix}}}\"\n"
        f"LOG_PREFIX={shlex.quote(log_prefix)}\n"
        f"WAIT_SECS={wait_seconds}\n"
        "if [ -z \"${ABACUS_WORKER_GPUS:-}\" ]; then\n"
        "    n=$(nvidia-smi -L | wc -l | tr -d ' ')\n"
        "    if [ -z \"$n\" ] || [ \"$n\" -lt 1 ]; then\n"
        "        echo 'error: no GPUs visible for MPS' >&2\n"
        "        exit 1\n"
        "    fi\n"
        "    i=0\n"
        "    gpus=''\n"
        "    while [ \"$i\" -lt \"$n\" ]; do\n"
        "        gpus=\"${gpus:+${gpus},}${i}\"\n"
        "        i=$((i + 1))\n"
        "    done\n"
        "    ABACUS_WORKER_GPUS=\"$gpus\"\n"
        "    export ABACUS_WORKER_GPUS\n"
        "fi\n"
        "export ABACUS_MPS_PIPE_PREFIX=\"$PREFIX\"\n"
        "STARTED=''\n"
        "CHILD_PID=''\n"
        "cleanup() {\n"
        "    for i in $STARTED; do\n"
        "        printf 'quit\\n' | CUDA_VISIBLE_DEVICES=\"$i\" "
        "CUDA_MPS_PIPE_DIRECTORY=\"${PREFIX}${i}\" "
        "CUDA_MPS_LOG_DIRECTORY=\"${LOG_PREFIX}${i}\" "
        "nvidia-cuda-mps-control >/dev/null 2>&1 || true\n"
        "    done\n"
        "}\n"
        "on_signal() {\n"
        "    code=\"$1\"\n"
        "    if [ -n \"$CHILD_PID\" ]; then\n"
        "        kill -TERM \"$CHILD_PID\" 2>/dev/null || true\n"
        "        wait \"$CHILD_PID\" 2>/dev/null || true\n"
        "    fi\n"
        "    cleanup\n"
        "    trap - EXIT\n"
        "    exit \"$code\"\n"
        "}\n"
        "trap cleanup EXIT\n"
        "trap 'on_signal 130' INT\n"
        "trap 'on_signal 143' TERM\n"
        "OLD_IFS=\"$IFS\"\n"
        "IFS=', '\n"
        "set -- $ABACUS_WORKER_GPUS\n"
        "IFS=\"$OLD_IFS\"\n"
        "for i in \"$@\"; do\n"
        "    [ -n \"$i\" ] || continue\n"
        "    pipe_dir=\"${PREFIX}${i}\"\n"
        "    log_dir=\"${LOG_PREFIX}${i}\"\n"
        "    mkdir -p \"$pipe_dir\" \"$log_dir\"\n"
        "    if ! CUDA_VISIBLE_DEVICES=\"$i\" "
        "CUDA_MPS_PIPE_DIRECTORY=\"$pipe_dir\" "
        "CUDA_MPS_LOG_DIRECTORY=\"$log_dir\" "
        "nvidia-cuda-mps-control -d; then\n"
        "        echo \"error: MPS daemon failed to start on GPU $i\" >&2\n"
        "        exit 1\n"
        "    fi\n"
        "    STARTED=\"${STARTED:+${STARTED} }${i}\"\n"
        "done\n"
        "for i in $STARTED; do\n"
        "    sock=\"${PREFIX}${i}/control\"\n"
        "    elapsed=0\n"
        "    while [ ! -S \"$sock\" ] && [ ! -e \"$sock\" ]; do\n"
        "        if [ \"$elapsed\" -ge \"$WAIT_SECS\" ]; then\n"
        "            echo \"error: MPS control socket $sock did not appear within ${WAIT_SECS}s\" >&2\n"
        "            exit 1\n"
        "        fi\n"
        "        sleep 1\n"
        "        elapsed=$((elapsed + 1))\n"
        "    done\n"
        "done\n"
        f"python scripts/vast/execute_notebook.py {nb_arg} {out_nb} {out_log} &\n"
        "CHILD_PID=$!\n"
        "rc=0\n"
        "wait \"$CHILD_PID\" || rc=$?\n"
        "exit \"$rc\"\n"
    )


def execute_command(
    root: Path, run_name: str, *, detach: bool = True, mps: bool = False, dev_dir: Path | None = None,
) -> list[str]:
    if not RUN_NAME.fullmatch(run_name):
        raise NotebookError("run name must be 1-64 letters, digits, dots, underscores, or hyphens")
    prefix, image = _container_prefix(
        root, container_name=f"abacus-run-{run_name}", detach=detach, include_6a=True, mps=mps,
        auto_worker_gpus=True, dev_dir=dev_dir,
    )
    # The notebook reads only the staged source, so the headless run gets no network. Jupyter keeps
    # the default bridge: its port is published through it. The name lets a deadline `docker stop` it.
    if mps:
        return [*prefix, "--network", "none", image, "sh", "-c", mps_entry_script(run_name)]
    return [
        *prefix, "--network", "none",
        image, "python", "scripts/vast/execute_notebook.py", NOTEBOOK,
        f"/outputs/{run_name}/{Path(NOTEBOOK).name}", f"/outputs/{run_name}/notebook.log",
    ]


def detached_command(
    root: Path,
    container_name: str,
    command: list[str] | None = None,
    *,
    mps: bool = False,
    dev_dir: Path | None = None,
) -> list[str]:
    """Build a detached, named, non---rm container command with explicit /dev/nvidia* mounts."""
    prefix, image = _container_prefix(
        root, container_name=container_name, detach=True, include_6a=True, mps=mps, dev_dir=dev_dir,
    )
    body = command if command else ["sleep", "infinity"]
    return [*prefix, "--network", "none", image, *body]


def h4_proof_commands(container_name: str, gpu_count: int) -> list[list[str]]:
    """Commands that verify GPU access survives `systemctl daemon-reload` in a new container process."""
    _validate_container_name(container_name)
    _validate_gpu_count(gpu_count)
    return [
        ["systemctl", "daemon-reload"],
        ["docker", "exec", container_name, "nvidia-smi", "-L"],
        [
            "docker", "exec", container_name, "python", "-c",
            f"import torch; assert torch.cuda.is_available() and torch.cuda.device_count()=={gpu_count}",
        ],
    ]


def run_h4_proof(container_name: str, gpu_count: int) -> int:
    for cmd in h4_proof_commands(container_name, gpu_count):
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            print(f"h4-proof failed ({' '.join(cmd)}): {detail}", file=sys.stderr)  # noqa: T201  # operator CLI diagnostic to stderr
            return result.returncode
    return 0


def canary_command(container_name: str) -> list[str]:
    _validate_container_name(container_name)
    return ["docker", "exec", container_name, "nvidia-smi", "-L"]


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canary_probe(container_name: str, *, now: Callable[[], str] | None = None) -> tuple[int, str]:
    timestamp = _utc_stamp() if now is None else now()
    result = subprocess.run(canary_command(container_name), check=False, capture_output=True, text=True, timeout=30)
    raw = result.stdout if result.returncode == 0 else (result.stderr or result.stdout)
    summary = "; ".join(line.strip() for line in raw.splitlines() if line.strip())
    status = "OK" if result.returncode == 0 else "FAIL"
    line = f"{timestamp} {status} exit={result.returncode}" + (f" {summary}" if summary else "")
    return result.returncode, line


def run_canary(  # noqa: PLR0913  # keyword-only canary loop options
    container_name: str,
    *,
    interval_seconds: float = CANARY_INTERVAL_SECONDS,
    log_path: Path | None = None,
    max_iterations: int | None = None,
    sleep: Callable[[float], object] = time.sleep,
    now: Callable[[], str] | None = None,
) -> int:
    _validate_container_name(container_name)
    if not (math.isfinite(interval_seconds) and interval_seconds > 0):
        raise NotebookError(f"interval must be positive, not {interval_seconds!r}")
    if max_iterations is not None and max_iterations < 1:
        raise NotebookError(f"iterations must be positive, not {max_iterations!r}")
    last_failure = 0
    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        code, line = canary_probe(container_name, now=now)
        if code != 0:
            last_failure = code
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
        else:
            print(line, flush=True)  # noqa: T201  # operator CLI canary output
        iteration += 1
        if max_iterations is None or iteration < max_iterations:
            sleep(interval_seconds)
    return last_failure


def mps_start_commands(container_name: str, gpu_count: int, *, mps: bool = False) -> list[list[str]]:
    """Per-GPU MPS daemon start commands inside `container_name`; refuses unless `mps` is True."""
    _validate_container_name(container_name)
    _validate_gpu_count(gpu_count)
    if not mps:
        raise NotebookError("MPS is off by default; pass --mps to start per-GPU MPS daemons")
    commands: list[list[str]] = []
    for i in range(gpu_count):
        pipe_dir = f"{MPS_PIPE_PREFIX}{i}"
        log_dir = f"{MPS_LOG_PREFIX}{i}"
        commands.append([
            "docker", "exec",
            "--env", f"CUDA_DEVICE_ORDER={CUDA_DEVICE_ORDER}",
            "--env", f"CUDA_VISIBLE_DEVICES={i}",
            "--env", f"CUDA_MPS_PIPE_DIRECTORY={pipe_dir}",
            "--env", f"CUDA_MPS_LOG_DIRECTORY={log_dir}",
            container_name,
            "sh", "-c", f"mkdir -p {pipe_dir} {log_dir} && exec nvidia-cuda-mps-control -d",
        ])
    return commands


def mps_stop_commands(container_name: str, gpu_count: int) -> list[list[str]]:
    """Send `quit` to each per-GPU MPS control daemon inside `container_name`."""
    _validate_container_name(container_name)
    _validate_gpu_count(gpu_count)
    return [
        [
            "docker", "exec",
            "--env", f"CUDA_DEVICE_ORDER={CUDA_DEVICE_ORDER}",
            "--env", f"CUDA_VISIBLE_DEVICES={i}",
            "--env", f"CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE_PREFIX}{i}",
            "--env", f"CUDA_MPS_LOG_DIRECTORY={MPS_LOG_PREFIX}{i}",
            container_name,
            "sh", "-c", "printf 'quit\\n' | nvidia-cuda-mps-control",
        ]
        for i in range(gpu_count)
    ]


def mps_start(container_name: str, gpu_count: int, *, mps: bool = False) -> int:
    for i, cmd in enumerate(mps_start_commands(container_name, gpu_count, mps=mps)):
        result = subprocess.run(cmd, check=False, timeout=30)
        if result.returncode != 0:
            print(  # noqa: T201  # operator CLI MPS error to stderr
                f"error: MPS daemon failed to start on GPU {i} in container {container_name} "
                f"(exit {result.returncode}); rolling back {i} started daemon(s)",
                file=sys.stderr,
            )
            if i > 0:
                mps_stop(container_name, i)
            return result.returncode
    return 0


def mps_stop(container_name: str, gpu_count: int) -> int:
    last_failure = 0
    for cmd in mps_stop_commands(container_name, gpu_count):
        result = subprocess.run(cmd, check=False, timeout=30)
        if result.returncode != 0:
            last_failure = result.returncode
    return last_failure


def mps_check_commands(container_name: str) -> tuple[list[str], list[str]]:
    """Queries run inside `container_name` to verify an nvidia-cuda-mps-server exists on every GPU."""
    _validate_container_name(container_name)
    order_env = ["--env", f"CUDA_DEVICE_ORDER={CUDA_DEVICE_ORDER}"]
    return (
        ["docker", "exec", *order_env, container_name, "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        [
            "docker", "exec", *order_env, container_name, "nvidia-smi",
            "--query-compute-apps=pid,process_name,gpu_uuid", "--format=csv,noheader",
        ],
    )


def _parse_mps_gpus(stdout: str) -> list[tuple[str, str]]:
    gpus: list[tuple[str, str]] = []
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            gpus.append((parts[0], parts[1]))
    return gpus


def _parse_mps_pids(stdout: str, gpus: list[tuple[str, str]]) -> dict[str, list[str]]:
    mps_pids: dict[str, list[str]] = {uuid: [] for _, uuid in gpus}
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        pid, proc_name, gpu_uuid = parts[0], parts[1], parts[2]
        if "nvidia-cuda-mps-server" in proc_name and gpu_uuid in mps_pids:
            mps_pids[gpu_uuid].append(pid)
    return mps_pids


def run_mps_check(container_name: str) -> int:
    """Print per-GPU MPS server status inside `container_name`; return 0 only if every GPU has one."""
    gpus_cmd, apps_cmd = mps_check_commands(container_name)
    gpus_res = subprocess.run(gpus_cmd, check=False, capture_output=True, text=True, timeout=30)
    if gpus_res.returncode != 0:
        detail = (gpus_res.stderr or gpus_res.stdout).strip()
        print(f"mps-check failed ({' '.join(gpus_cmd)}): {detail}", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
        return gpus_res.returncode
    gpus = _parse_mps_gpus(gpus_res.stdout)
    if not gpus:
        print("mps-check failed: no GPUs reported by nvidia-smi", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
        return 1
    apps_res = subprocess.run(apps_cmd, check=False, capture_output=True, text=True, timeout=30)
    if apps_res.returncode != 0:
        detail = (apps_res.stderr or apps_res.stdout).strip()
        print(f"mps-check failed ({' '.join(apps_cmd)}): {detail}", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
        return apps_res.returncode
    mps_pids = _parse_mps_pids(apps_res.stdout, gpus)
    all_present = True
    for index, uuid in gpus:
        pids = mps_pids[uuid]
        if pids:
            print(f"GPU {index} ({uuid}): MPS OK (pids={','.join(pids)})", flush=True)  # noqa: T201  # operator CLI status output
        else:
            print(f"GPU {index} ({uuid}): MPS MISSING", flush=True)  # noqa: T201  # operator CLI status output
            all_present = False
    return 0 if all_present else 1


SAMPLER_COMMAND = [
    "nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "1000",
]


def sampler_stats(path: Path) -> dict[str, float | int | None]:
    util: list[int] = []
    memory: list[int] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        lines = []
    for line in lines:
        try:
            u, m = (int(part) for part in line.split(","))
        except ValueError:
            continue  # partial last line or an [N/A] reading
        util.append(u)
        memory.append(m)
    return {
        "gpu_util_mean": round(sum(util) / len(util), 3) if util else None,
        "gpu_util_max": max(util) if util else None,
        "gpu_mem_used_mib_max": max(memory) if memory else None,
    }


# The staged config the session helper copies next to the source on the VM.
CONFIG_PATH = Path(__file__).resolve().parents[2] / "infra" / "vast" / "instance.json"


def configured_max_hours() -> float | None:
    """rental.max_runtime_hours from the staged config; None when it is absent or unusable."""
    try:
        hours = float(json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["rental"]["max_runtime_hours"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return hours if math.isfinite(hours) and hours > 0 else None


TIMEOUT_EXIT_CODE = 124  # as timeout(1)
STOP_GRACE_SECONDS = 60  # SIGTERM to the notebook runner, which saves the notebook before it exits


def _query_gpu_names() -> list[str]:
    gpus = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        check=False, capture_output=True, text=True, timeout=30,
    )
    return [line.strip() for line in gpus.stdout.splitlines() if line.strip()] if gpus.returncode == 0 else []


def _query_gpu_driver() -> str | None:
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=False, capture_output=True, text=True, timeout=30,
        )
        driver_lines = driver.stdout.splitlines() if driver.returncode == 0 else []
        return driver_lines[0].strip() or None if driver_lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def _stop_timed_out_container(run_name: str) -> bool:
    try:
        stop_failed = subprocess.run(
            ["docker", "stop", "--time", str(STOP_GRACE_SECONDS), f"abacus-run-{run_name}"],
            check=False, capture_output=True, text=True, timeout=STOP_GRACE_SECONDS + 60,
        ).returncode != 0
    except subprocess.TimeoutExpired:
        stop_failed = True
    if stop_failed:
        print(f"warning: docker stop abacus-run-{run_name} failed; the GPU container may still "  # noqa: T201  # operator CLI warning to stderr
              "be running: check `docker ps`", file=sys.stderr)
    return stop_failed


def _stop_sampler(sampler: subprocess.Popen[str] | None) -> None:
    if sampler is None:
        return
    sampler.terminate()
    try:
        sampler.wait(timeout=10)
    except subprocess.TimeoutExpired:
        sampler.kill()
        sampler.wait()


def timed_execute(
    root: Path,
    run_name: str,
    *,
    monotonic=time.monotonic,
    max_hours: float | None = None,
    mps: bool = False,
) -> int:
    """Run the notebook headless and write outputs/<run>/timing.json.

    With max_hours, a run still going after that long is stopped with SIGTERM (the runner saves the
    notebook as far as it got) and recorded as timed out with exit code 124.
    """
    run_dir = root / "outputs" / run_name
    if run_dir.exists():
        raise NotebookError(f"run directory already exists: {run_dir}")
    command = execute_command(root, run_name, detach=False, mps=mps)
    source = runtime_for(root)
    gpu_names = _query_gpu_names()
    raw_worker_gpus = os.environ.get("ABACUS_WORKER_GPUS", "").strip()
    if raw_worker_gpus:
        gpu_ids = _parse_worker_gpus(raw_worker_gpus)
    else:
        gpu_ids = default_worker_gpus() or [str(i) for i in range(len(gpu_names))]
    image_idx = command.index(source[1])
    if gpu_ids and not any(part.startswith("ABACUS_WORKER_GPUS=") for part in command[:image_idx]):
        command[image_idx:image_idx] = ["--env", f"ABACUS_WORKER_GPUS={','.join(gpu_ids)}"]
    gpu_driver = _query_gpu_driver()
    run_dir.mkdir()
    started_at = datetime.now(timezone.utc).isoformat()
    start = monotonic()
    csv_path = run_dir / "nvidia-smi.csv"
    sampler = None
    sampler_error = None
    timed_out = False
    stop_failed = False
    with csv_path.open("w", encoding="utf-8") as sink:
        try:
            sampler = subprocess.Popen(SAMPLER_COMMAND, stdout=sink, stderr=subprocess.DEVNULL)
        except OSError as error:
            sampler_error = f"nvidia-smi sampler did not start: {error}"
        try:
            with (run_dir / "run.log").open("w", encoding="utf-8") as run_log:  # kernel and container output
                try:
                    exit_code = subprocess.run(
                        command, check=False, stdout=run_log, stderr=subprocess.STDOUT,
                        timeout=None if max_hours is None else max_hours * 3600,
                    ).returncode
                except subprocess.TimeoutExpired:
                    # Killing the docker client leaves the container running, so stop it by name.
                    timed_out, exit_code = True, TIMEOUT_EXIT_CODE
                    stop_failed = _stop_timed_out_container(run_name)
        finally:
            _stop_sampler(sampler)
    wall = round(monotonic() - start, 3)
    record = {
        "notebook": NOTEBOOK,
        "source_sha": source[0].name,
        "runtime_image": source[1],
        "runtime_image_id": source[2],
        "settings": forwarded_settings(),
        "mps": mps,
        "gpu_ids": gpu_ids,
        "gpus": gpu_names,
        "gpu_driver": gpu_driver,
        "started_at": started_at,
        "wall_seconds": wall,
        "exit_code": exit_code,
        "max_hours": max_hours,
        "timed_out": timed_out,
        "stop_failed": stop_failed,
        "cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        **sampler_stats(csv_path),
        "gpu_sampler_error": sampler_error,
    }
    (run_dir / "timing.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return exit_code


def positive_hours(value: str) -> float:
    try:
        hours = float(value)
    except ValueError:
        hours = math.nan
    if not (math.isfinite(hours) and hours > 0):
        raise argparse.ArgumentTypeError(f"hours must be a positive number, not {value!r}")
    return hours


def _launch_subcommand(args: argparse.Namespace) -> int:
    body = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if args.mps:
        if args.gpus is None:
            raise NotebookError("--mps requires --gpus N")
        _validate_gpu_count(args.gpus)
    cmd = detached_command(args.root.expanduser().resolve(), args.name, body or None, mps=args.mps)
    code = subprocess.run(cmd, check=False).returncode
    if code != 0:
        return code
    if args.mps:
        mps_code = mps_start(args.name, args.gpus, mps=True)
        if mps_code != 0:
            stop_res = subprocess.run(
                ["docker", "stop", args.name],
                check=False, capture_output=True, text=True, timeout=STOP_GRACE_SECONDS + 60,
            )
            if stop_res.returncode != 0:
                print(f"warning: docker stop {args.name} failed after MPS start failure", file=sys.stderr)  # noqa: T201  # operator CLI warning to stderr
            print(f"error: launch --mps aborted for container {args.name}; container stopped", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
            return mps_code
    return 0


def _run_subcommand(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_h4 = sub.add_parser("h4-proof", help="run systemctl daemon-reload and verify GPU access in a new container process")
    p_h4.add_argument("--container", required=True)
    p_h4.add_argument("--gpus", type=int, required=True)

    p_canary = sub.add_parser("canary", help="run nvidia-smi -L in the container every 5 minutes")
    p_canary.add_argument("--container", required=True)
    p_canary.add_argument("--interval", type=float, default=CANARY_INTERVAL_SECONDS)
    p_canary.add_argument("--log", type=Path, default=None)
    p_canary.add_argument("--iterations", type=int, default=None)

    p_mps_start = sub.add_parser("mps-start", help="start one MPS daemon per GPU inside the container (off unless --mps)")
    p_mps_start.add_argument("gpus", type=int)
    p_mps_start.add_argument("--container", required=True)
    p_mps_start.add_argument("--mps", action="store_true", default=False)

    p_mps_stop = sub.add_parser("mps-stop", help="send quit to each per-GPU MPS daemon inside the container")
    p_mps_stop.add_argument("gpus", type=int)
    p_mps_stop.add_argument("--container", required=True)

    p_mps_check = sub.add_parser("mps-check", help="verify an nvidia-cuda-mps-server is running on every GPU in the container")
    p_mps_check.add_argument("--container", required=True)

    p_launch = sub.add_parser(
        "launch",
        help="start a detached, named, hardened interactive container without --rm "
             "(for unattended runs with MPS started before the workload, use --execute --mps)",
    )
    p_launch.add_argument("--root", type=Path, default=Path.home() / "abacus")
    p_launch.add_argument("--name", required=True)
    p_launch.add_argument(
        "--mps", action="store_true", default=False,
        help="start per-GPU MPS daemons after container launch (rolls back started daemons and stops "
             "the container on failure; the --execute --mps path starts MPS before the workload and is unaffected)",
    )
    p_launch.add_argument("--gpus", type=int, default=None)
    p_launch.add_argument("command", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.subcommand == "h4-proof":
        return run_h4_proof(args.container, args.gpus)
    if args.subcommand == "canary":
        return run_canary(
            args.container, interval_seconds=args.interval, log_path=args.log, max_iterations=args.iterations,
        )
    if args.subcommand == "mps-start":
        return mps_start(args.container, args.gpus, mps=args.mps)
    if args.subcommand == "mps-stop":
        return mps_stop(args.container, args.gpus)
    if args.subcommand == "mps-check":
        return run_mps_check(args.container)
    return _launch_subcommand(args)


def _run_main_action(args: argparse.Namespace) -> int:
    if args.execute:
        max_hours = args.max_hours or configured_max_hours()
        if max_hours is None:
            print(f"warning: no time limit: pass --max-hours, or stage {CONFIG_PATH} with rental.max_runtime_hours; "  # noqa: T201  # operator CLI warning to stderr
                  "a hung cell will bill until you stop the box", file=sys.stderr)
        code = timed_execute(args.root.expanduser().resolve(), args.execute, max_hours=max_hours, mps=args.mps)
        print(f"timing written to outputs/{args.execute}/timing.json (exit {code})", flush=True)  # noqa: T201  # operator CLI status output
        return code
    if args.mps:
        raise NotebookError("--mps is only supported with --execute")
    command = docker_command(args.root.expanduser().resolve(), args.port)
    _remove_stale_container(f"abacus-jupyter-{args.port}")
    print(f"JupyterLab will listen on VM localhost:{args.port}; open an SSH tunnel from your laptop.", flush=True)  # noqa: T201  # operator CLI status output
    return subprocess.run(command, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    if raw_argv and raw_argv[0] in SUBCOMMANDS:
        try:
            return _run_subcommand(raw_argv)
        except (NotebookError, OSError, subprocess.TimeoutExpired) as error:
            print(f"error: {error}", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
            return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "abacus")
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument(
        "--execute", metavar="RUN_NAME",
        help="run the notebook headless into outputs/RUN_NAME and record timing.json",
    )
    parser.add_argument(
        "--max-hours", type=positive_hours, metavar="HOURS",
        default=os.environ.get("ABACUS_RUN_MAX_HOURS") or None,  # argparse applies type= to string defaults
        help="with --execute: stop the run after this many hours (default: ABACUS_RUN_MAX_HOURS, else the "
             "staged config's rental.max_runtime_hours); set it to the runtime you have left, because "
             "nothing else ends a hung run. JupyterLab has no limit",
    )
    parser.add_argument(
        "--mps", action="store_true", default=False,
        help="with --execute: start one CUDA MPS daemon per GPU inside the container and stop them on exit",
    )
    args = parser.parse_args(raw_argv)
    try:
        return _run_main_action(args)
    except (NotebookError, OSError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
