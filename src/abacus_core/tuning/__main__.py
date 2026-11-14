"""Entry point for ``python -m abacus_core.tuning``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
