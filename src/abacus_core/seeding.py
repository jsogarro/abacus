"""Shared Python and NumPy random seeding."""

from __future__ import annotations

import os
import platform
import random
from dataclasses import dataclass

import numpy as np

SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass(frozen=True, slots=True)
class SeedRecord:
    """Seed and runtime metadata observed when seeding the process."""

    seed: int
    python_hash_seed: str | None
    python_version: str
    numpy_version: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "python_hash_seed": self.python_hash_seed,
            "python_version": self.python_version,
            "numpy_version": self.numpy_version,
        }


def seed_everything(seed: int) -> tuple[np.random.Generator, SeedRecord]:
    """Seed Python and NumPy global RNGs and return an independent generator."""
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an exact Python int in range 0..4294967295")

    random.seed(seed)
    np.random.seed(seed)
    generator = np.random.default_rng(seed)
    record = SeedRecord(
        seed=seed,
        python_hash_seed=os.environ.get("PYTHONHASHSEED"),
        python_version=platform.python_version(),
        numpy_version=np.__version__,
    )
    return generator, record


# ponytail: add torch seeding at a future model entry point; keep torch out of this utility.
