"""Restricted wild bootstrap of the HC3 Wald statistic, the Granger primary p-value at h = 1 (N2).

Residuals come from the restricted fit (cause block dropped) and are flipped by Rademacher
weights. B = 1,999 draws, extended on the same stream to 19,999 when p < 0.05, so the
smallest p-value is 1/20,000. That sits just below BH's first threshold at the h = 1 family
size (0.05 / 860), and it limits the BY count (DU-003). The seed is a hash of the caller's key, so a pair's p-value does not
depend on the order or number of workers (D-082).
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

WILD_B = 1999
WILD_B_EXTENDED = 19_999
WILD_EXTEND_BELOW = 0.05
WILD_SEED_BASE = 20261120
_CHUNK = 1000


def wild_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{WILD_SEED_BASE}|{key}".encode()).digest()[:8], "little")


Array = NDArray[np.float64]


def _hc3_wald(A: Array, c: Array, e: Array, lev: Array) -> Array:
    V = np.einsum("ai,...i,ci->...ac", A, e**2 / (1 - lev) ** 2, A)
    wald: Array = np.einsum("...a,...a->...", c, np.linalg.solve(V, c[..., None])[..., 0])
    return wald


def wild_hc3_pvalue(
    y: Array, design: Array, cause_cols: Sequence[int], key: str,
) -> tuple[float, float]:
    """Return (HC3 Wald / restriction count, bootstrap p-value) for the cause block."""
    cause = np.asarray(cause_cols)
    P = np.linalg.solve(design.T @ design, design.T)
    A = P[cause]
    lev = np.einsum("ij,ji->i", design, P)
    wald = float(_hc3_wald(A, A @ y, y - design @ (P @ y), lev))
    kept = design[:, np.setdiff1d(np.arange(design.shape[1]), cause)]
    restricted = y - kept @ np.linalg.lstsq(kept, y, rcond=None)[0]
    rng = np.random.default_rng(wild_seed(key))

    def exceed(draws: int) -> int:
        hits = 0
        for start in range(0, draws, _CHUNK):
            ystar = restricted * rng.choice([-1.0, 1.0], size=(min(_CHUNK, draws - start), len(y)))
            hits += int(np.sum(_hc3_wald(A, ystar @ A.T, ystar - (ystar @ P.T) @ design.T, lev) >= wald))
        return hits

    hits, total = exceed(WILD_B), WILD_B
    if (1 + hits) / (total + 1) < WILD_EXTEND_BELOW:
        hits, total = hits + exceed(WILD_B_EXTENDED - WILD_B), WILD_B_EXTENDED
    return wald / len(cause), (1 + hits) / (total + 1)


def by_floor_limited(m: int, alpha: float) -> bool:
    """True when BY's first step over ``m`` tests is below the smallest p-value this returns.

    BY then rejects only when enough pairs sit at the 1/20,000 floor, so its count says
    more about the draw count than about the data (DU-003).
    """
    if m < 1:
        return False
    harmonic = sum(1.0 / i for i in range(1, m + 1))
    return alpha / (m * harmonic) < 1.0 / (WILD_B_EXTENDED + 1)
