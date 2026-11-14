"""Shared fixtures for the Vast tooling tests: load a script, stub a command, run a shell function."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType


def load_script(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stub(directory: Path, name: str, body: str) -> None:
    """Write an executable bash stub named `name` into `directory`."""
    path = directory / name
    path.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


def run_shell(
    script: Path, body: str, *arguments: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Source `script`, then run `body` with `arguments` as $1..."""
    return subprocess.run(
        ["bash", "-c", 'source "$1"; shift; ' + body, "vast-script-test", str(script), *arguments],
        check=False, capture_output=True, text=True, env=env,
    )
