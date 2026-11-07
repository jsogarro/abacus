#!/usr/bin/env python3
"""Serve the staged Abacus notebook on the VM through a localhost-only port."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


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


def docker_command(root: Path, port: int) -> list[str]:
    if port < 1024 or port > 65535:
        raise NotebookError("port must be between 1024 and 65535")
    source, image, expected_id = runtime_for(root)
    inspected = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        check=False, capture_output=True, text=True, timeout=30,
    )
    if inspected.returncode != 0 or inspected.stdout.strip() != expected_id:
        raise NotebookError("GPU runtime image does not match pinned provenance")
    return [
        "docker", "run", "--rm", "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}",
        "--env", "HOME=/tmp", "--publish", f"127.0.0.1:{port}:8888",
        "--mount", f"type=bind,source={source},target=/work,readonly",
        "--mount", f"type=bind,source={root / 'outputs'},target=/outputs",
        "--workdir", "/work", image, "python", "-m", "jupyterlab",
        "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/work",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "abacus")
    parser.add_argument("--port", type=int, default=8888)
    args = parser.parse_args()
    try:
        command = docker_command(args.root.expanduser().resolve(), args.port)
        print(f"JupyterLab will listen on VM localhost:{args.port}; open an SSH tunnel from your laptop.", flush=True)
        return subprocess.run(command, check=False).returncode
    except (NotebookError, OSError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
