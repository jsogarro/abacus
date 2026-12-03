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
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

WILD_B = 1999
WILD_B_EXTENDED = 19_999
WILD_EXTEND_BELOW = 0.05
WILD_SEED_BASE = 20261120
#: Own seed namespace for the h > 1 dependent wild bootstrap (DU-015). Distinct
#: from ``WILD_SEED_BASE`` so an h = 1 pair and an h > 1 pair never share a stream.
DEPENDENT_WILD_SEED_BASE = 20261203
_CHUNK = 1000


def wild_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{WILD_SEED_BASE}|{key}".encode()).digest()[:8], "little")


def dependent_wild_seed(key: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{DEPENDENT_WILD_SEED_BASE}|{key}".encode()).digest()[:8], "little"
    )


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


def hac_bandwidth(horizon: int) -> int:
    """Bartlett HAC bandwidth ``L = max(h − 1, 4)``, the pinned ``nw_bandwidth`` rule."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return max(horizon - 1, 4)


def bartlett_hac_wald(
    y: Array, design: Array, cause_cols: Sequence[int], bandwidth: int,
) -> tuple[float, float]:
    """Bartlett HAC Wald of the cause block, matching the pinned ``hac_wald_numpy``.

    Returns ``(stat, wald)`` where ``stat`` is the Wald divided by the restriction
    count. Meat uses the Bartlett kernel with lags 1..``bandwidth`` and the
    ``n / (n − k)`` correction. This module cannot import the notebook helper, so
    the formula is written here and the unit tests compare the two on a fixture.
    """
    n_obs, n_cols = int(design.shape[0]), int(design.shape[1])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    scores = design * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, bandwidth + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        weight = 1.0 - lag / (bandwidth + 1.0)
        meat = meat + weight * (gamma + gamma.T)
    meat = meat * (n_obs / (n_obs - n_cols))
    inverse = np.linalg.inv(design.T @ design)
    covariance = inverse @ meat @ inverse
    cause = np.asarray(cause_cols)
    middle = covariance[np.ix_(cause, cause)]
    wald = float(beta[cause] @ np.linalg.solve(middle, beta[cause]))
    return wald / len(cause), wald


def dependent_multipliers(n: int, horizon: int, rng: np.random.Generator) -> Array:
    """Shao (2010) dependent Gaussian multipliers of bandwidth ``horizon``.

    ``W_t = h^{-1/2} · Σ_{j=0}^{h-1} ε_{t+j}`` with ``ε`` i.i.d. N(0, 1) of length
    ``n + h − 1``, so ``Cov(W_t, W_s) = max(0, 1 − |t − s| / h)``.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    eps = rng.standard_normal(n + horizon - 1)
    kernel = np.full(horizon, 1.0 / np.sqrt(horizon))
    weights = np.convolve(eps, kernel, mode="valid")
    return np.asarray(weights, dtype=np.float64)


def _dependent_multipliers_batch(
    n: int, horizon: int, rng: np.random.Generator, batch: int,
) -> Array:
    eps = rng.standard_normal((batch, n + horizon - 1))
    windows = sliding_window_view(eps, horizon, axis=1)
    return np.asarray(windows.sum(axis=2) / np.sqrt(horizon), dtype=np.float64)


def _bartlett_hac_stat_batch(
    targets: Array,
    design: Array,
    cause: Array,
    bandwidth: int,
    xtx_inv: Array,
) -> Array:
    n_obs, n_cols = int(design.shape[0]), int(design.shape[1])
    beta = (xtx_inv @ (design.T @ targets.T)).T
    residual = targets - beta @ design.T
    scores = design[None, :, :] * residual[:, :, None]
    meat = np.matmul(scores.transpose(0, 2, 1), scores)
    for lag in range(1, bandwidth + 1):
        gamma = np.matmul(scores[:, lag:, :].transpose(0, 2, 1), scores[:, :-lag, :])
        weight = 1.0 - lag / (bandwidth + 1.0)
        meat = meat + weight * (gamma + gamma.transpose(0, 2, 1))
    meat = meat * (n_obs / (n_obs - n_cols))
    covariance = np.matmul(np.matmul(xtx_inv, meat), xtx_inv)
    middle = covariance[:, cause[:, None], cause]
    cause_beta = beta[:, cause]
    solved = np.linalg.solve(middle, cause_beta[..., None])[..., 0]
    wald = np.einsum("bi,bi->b", cause_beta, solved)
    return np.asarray(wald / len(cause), dtype=np.float64)


def dependent_wild_hac_pvalue(
    y: Array,
    design: Array,
    cause_cols: Sequence[int],
    key: str,
    *,
    horizon: int,
    draws: int | None = None,
    extend: bool = True,
) -> tuple[float, float]:
    """Return (Bartlett HAC Wald / restriction count, dependent-wild p-value).

    Residuals come from the restricted fit (cause block dropped). Each draw is
    ``y* = ũ ⊙ W`` with Shao (2010) multipliers of bandwidth ``horizon``. B
    defaults to 1,999, extended on the same stream to 19,999 when p < 0.05.
    ``draws`` and ``extend`` are test-only; production callers omit them.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(design, dtype=np.float64)
    bandwidth = hac_bandwidth(horizon)
    stat, _wald = bartlett_hac_wald(y_arr, x_arr, cause_cols, bandwidth)
    cause = np.asarray(cause_cols)
    kept = x_arr[:, np.setdiff1d(np.arange(x_arr.shape[1]), cause)]
    restricted = y_arr - kept @ np.linalg.lstsq(kept, y_arr, rcond=None)[0]
    rng = np.random.default_rng(dependent_wild_seed(key))
    n_obs = int(y_arr.shape[0])
    xtx_inv = np.linalg.inv(x_arr.T @ x_arr)
    base = WILD_B if draws is None else draws
    if type(base) is not int or base < 1:
        raise ValueError("draws must be a positive integer")

    def exceed(count: int) -> int:
        hits = 0
        for start in range(0, count, _CHUNK):
            batch = min(_CHUNK, count - start)
            weights = _dependent_multipliers_batch(n_obs, horizon, rng, batch)
            ystar = restricted * weights
            draw_stat = _bartlett_hac_stat_batch(ystar, x_arr, cause, bandwidth, xtx_inv)
            hits += int(np.sum(draw_stat >= stat))
        return hits

    hits, total = exceed(base), base
    if extend and (1 + hits) / (total + 1) < WILD_EXTEND_BELOW:
        extra = WILD_B_EXTENDED - base
        if extra > 0:
            hits, total = hits + exceed(extra), WILD_B_EXTENDED
    return stat, (1 + hits) / (total + 1)


def by_floor_limited(m: int, alpha: float) -> bool:
    """True when BY's first step over ``m`` tests is below the smallest p-value this returns.

    BY then rejects only when enough pairs sit at the 1/20,000 floor, so its count says
    more about the draw count than about the data (DU-003).
    """
    if m < 1:
        return False
    harmonic = sum(1.0 / i for i in range(1, m + 1))
    return alpha / (m * harmonic) < 1.0 / (WILD_B_EXTENDED + 1)
