"""Versioned deterministic reference trace for the shared reproducibility checks."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence

import numpy as np

from .seeding import SEEDS, seed_everything
from .timing import _digest as _canonical_digest

REFERENCE_SCHEMA = "abacus-determinism-reference-v1"


def reference_trace(seed: int) -> dict[str, object]:
    """Return the small, versioned RNG and elementwise-arithmetic trace."""
    rng, _ = seed_everything(seed)
    ints = rng.integers(0, 2**62, size=64, dtype=np.int64).astype("<i8")
    uniforms = rng.random(64)
    mixed = (uniforms * 3.0 + ints.astype(np.float64) * 2.0**-40).astype("<f8")
    return {
        "schema": REFERENCE_SCHEMA,
        "seed": seed,
        "numpy": np.__version__,
        "python_random": [random.random().hex() for _ in range(8)],
        "legacy_numpy": [float(value).hex() for value in np.random.random(8)],
        "int64_le": ints.tobytes().hex(),
        "float64_le": mixed.tobytes().hex(),
    }


def reference_digest(seed: int) -> str:
    """Return the canonical SHA-256 digest for one reference trace."""
    return _canonical_digest(reference_trace(seed))


def main(argv: Sequence[str] | None = None) -> int:
    """Print the fixed five-seed reference manifest as one JSON line."""
    argparse.ArgumentParser(prog="python -m abacus_core.determinism").parse_args(argv)
    result = {
        "schema": REFERENCE_SCHEMA,
        "numpy": np.__version__,
        "digests": {str(seed): reference_digest(seed) for seed in SEEDS},
    }
    sys.stdout.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


# ponytail: give any future model its own trace and schema; this covers only these RNG streams.
if __name__ == "__main__":
    raise SystemExit(main())
