"""One mypy incremental cache per test process for the typing canaries.

Each canary spawned ``mypy --strict`` with a fresh ``--cache-dir``, so mypy
re-analysed pandas and the package stubs from scratch every time (measured
12.8 s cold against 0.9 s warm).  The cache is keyed by file path, content and
options, so sharing it between canaries changes no diagnostic.
"""
from __future__ import annotations

import atexit
from pathlib import Path
import shutil
import tempfile

_DIRECTORY: Path | None = None


def shared_mypy_cache_dir() -> Path:
    global _DIRECTORY
    if _DIRECTORY is None:
        _DIRECTORY = Path(tempfile.mkdtemp(prefix="abacus-mypy-cache-", dir="/tmp"))
        atexit.register(shutil.rmtree, _DIRECTORY, True)
    return _DIRECTORY
