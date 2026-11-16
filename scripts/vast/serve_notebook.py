#!/usr/bin/env python3
"""Serve the staged Abacus notebook on VM localhost, or run it headless and time it."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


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
FORWARDED_PREFIX = "ABACUS_6A_"


def forwarded_settings() -> dict[str, str]:
    """The notebook's ABACUS_6A_* run switches; nothing else reaches the container."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(FORWARDED_PREFIX)}


def _container_prefix(root: Path) -> tuple[list[str], str]:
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
    prefix = [
        "docker", "run", "--rm", "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
        "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp",
        "--env", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "--env", "PYTORCH_NVML_BASED_CUDA_CHECK=1", *commit_env,
        # HOME is /tmp, so a read-only root with a tmpfs /tmp is enough for Jupyter and the kernel.
        "--read-only", "--tmpfs", "/tmp",
        "--mount", f"type=bind,source={source},target=/work,readonly",
        "--mount", f"type=bind,source={root / 'outputs'},target=/outputs",
        "--workdir", "/work",
    ]
    return prefix, image


def docker_command(root: Path, port: int) -> list[str]:
    if port < 1024 or port > 65535:
        raise NotebookError("port must be between 1024 and 65535")
    prefix, image = _container_prefix(root)
    return [
        *prefix, "--publish", f"127.0.0.1:{port}:8888", image, "python", "-m", "jupyterlab",
        "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/work",
    ]


def execute_command(root: Path, run_name: str) -> list[str]:
    if not RUN_NAME.fullmatch(run_name):
        raise NotebookError("run name must be 1-64 letters, digits, dots, underscores, or hyphens")
    prefix, image = _container_prefix(root)
    settings = [arg for k, v in forwarded_settings().items() for arg in ("--env", f"{k}={v}")]
    # The notebook reads only the staged source, so the headless run gets no network. Jupyter keeps
    # the default bridge: its port is published through it. The name lets a deadline `docker stop` it.
    return [
        *prefix, "--network", "none", "--name", f"abacus-run-{run_name}", *settings,
        image, "python", "scripts/vast/execute_notebook.py", NOTEBOOK,
        f"/outputs/{run_name}/{Path(NOTEBOOK).name}", f"/outputs/{run_name}/notebook.log",
    ]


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


def timed_execute(root: Path, run_name: str, *, monotonic=time.monotonic, max_hours: float | None = None) -> int:
    """Run the notebook headless and write outputs/<run>/timing.json.

    With max_hours, a run still going after that long is stopped with SIGTERM (the runner saves the
    notebook as far as it got) and recorded as timed out with exit code 124.
    """
    run_dir = root / "outputs" / run_name
    if run_dir.exists():
        raise NotebookError(f"run directory already exists: {run_dir}")
    command = execute_command(root, run_name)
    source = runtime_for(root)
    gpus = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        check=False, capture_output=True, text=True, timeout=30,
    )
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=False, capture_output=True, text=True, timeout=30,
        )
        driver_lines = driver.stdout.splitlines() if driver.returncode == 0 else []
        gpu_driver = driver_lines[0].strip() or None if driver_lines else None
    except (OSError, subprocess.SubprocessError):
        gpu_driver = None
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
                    # Killing the docker client leaves the --rm container running, so stop it by name.
                    timed_out, exit_code = True, TIMEOUT_EXIT_CODE
                    try:
                        stop_failed = subprocess.run(
                            ["docker", "stop", "--time", str(STOP_GRACE_SECONDS), f"abacus-run-{run_name}"],
                            check=False, capture_output=True, text=True, timeout=STOP_GRACE_SECONDS + 60,
                        ).returncode != 0
                    except subprocess.TimeoutExpired:
                        stop_failed = True
                    if stop_failed:
                        print(f"warning: docker stop abacus-run-{run_name} failed; the GPU container may still "
                              "be running: check `docker ps`", file=sys.stderr)
        finally:
            if sampler is not None:
                sampler.terminate()
                try:
                    sampler.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                    sampler.wait()
    wall = round(monotonic() - start, 3)
    record = {
        "notebook": NOTEBOOK,
        "source_sha": source[0].name,
        "runtime_image": source[1],
        "runtime_image_id": source[2],
        "settings": forwarded_settings(),
        "gpus": [line.strip() for line in gpus.stdout.splitlines() if line.strip()] if gpus.returncode == 0 else [],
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


def main() -> int:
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
    args = parser.parse_args()
    try:
        if args.execute:
            max_hours = args.max_hours or configured_max_hours()
            if max_hours is None:
                print(f"warning: no time limit: pass --max-hours, or stage {CONFIG_PATH} with rental.max_runtime_hours; "
                      "a hung cell will bill until you stop the box", file=sys.stderr)
            code = timed_execute(args.root.expanduser().resolve(), args.execute, max_hours=max_hours)
            print(f"timing written to outputs/{args.execute}/timing.json (exit {code})", flush=True)
            return code
        command = docker_command(args.root.expanduser().resolve(), args.port)
        print(f"JupyterLab will listen on VM localhost:{args.port}; open an SSH tunnel from your laptop.", flush=True)
        return subprocess.run(command, check=False).returncode
    except (NotebookError, OSError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
