"""Synthetic fold generators, edge tiering and screen checks for the light-graph study (T5, T6).

No file under ``data/`` or ``verification/`` is read: every fold is drawn from deterministic
SHA-256-derived RNG streams. Train and test splits always draw from independent streams so
held-out rows cannot affect training inputs, screening or fitted state.
"""
from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import sys
from typing import Any, NamedTuple

import numpy as np
from scipy import stats as scipy_stats
import torch
from torch import Tensor

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_synthetic as syn  # noqa: E402

PARITY_SEEDS: tuple[int, ...] = tuple(range(5))
DEV_SEEDS: tuple[int, ...] = (5, 6)
CONFIRM_SEEDS: tuple[int, ...] = tuple(range(11, 21))
REPLICATION_SEEDS: tuple[int, ...] = tuple(range(21, 31))
SCREEN_CHECK_SEEDS: tuple[int, ...] = tuple(range(1000, 1200))

TIER_CORE = 0
TIER_CANDIDATE = 1
VALID_TIERS = frozenset({"single", "core", "merged10", "merged20", "two"})
VALID_A3_EDGE_SETS = frozenset({"c", "q", "m", "t", "none", "zero", "true", "rand", "k2", "k3", "rk2", "rk3"})
SCREENED_LIKE_GENERATORS = frozenset({"screened", "nonlin"})

TWOHOP_COEF: dict[str, float] = {"noise": 0.0, "moderate": 0.7, "strong": 1.4}
_D066_KIND_TO_REGIME: dict[str, str] = {"noise": "noise", "signal": "moderate", "strong": "strong"}


def stream_seed(component: str, seed: int) -> int:
    """Derive a 64-bit RNG seed from ``(component, seed)`` via SHA-256 (no additive offsets)."""
    return int.from_bytes(hashlib.sha256(f"{component}:{seed}".encode()).digest()[:8], "big")


def _validate_edge_structure(edge_index: Tensor, edge_tier: Tensor) -> None:
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    n_edges = int(edge_index.shape[1])
    if tuple(edge_tier.shape) != (n_edges,):
        raise ValueError(f"edge_tier shape {tuple(edge_tier.shape)} does not match E={n_edges}")
    if n_edges:
        tiers = set(edge_tier.tolist())
        if not tiers.issubset({TIER_CORE, TIER_CANDIDATE}):
            raise ValueError(f"edge_tier values must be in {{0, 1}}, got {sorted(tiers)}")
        pairs = list(zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True))
        if len(set(pairs)) != len(pairs):
            raise ValueError("duplicate edge (including an edge assigned to two tiers)")


class GraphEdges(NamedTuple):
    edge_index: Tensor
    edge_type: Tensor
    edge_q: Tensor | None
    edge_sign: Tensor | None


@dataclass(frozen=True)
class ScreenStats:
    """Train-only screen statistics for all 29 candidates (stored outside ``fold_sha256``)."""

    candidates: tuple[int, ...]
    t_stat: np.ndarray
    p_val: np.ndarray
    q_val: np.ndarray
    sign: np.ndarray
    sha256: str


@dataclass(frozen=True)
class GraphFold:
    x_train: Tensor
    x_test: Tensor
    f_train: np.ndarray
    f_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    oracle_train: np.ndarray
    oracle_test: np.ndarray
    planted_test: np.ndarray
    edge_index: Tensor
    edge_tier: Tensor
    edge_is_true: Tensor
    edge_is_fallback: Tensor
    edge_q: Tensor | None
    edge_sign: Tensor | None
    kind: str
    generator: str
    fold_sha256: str
    y_test_sha256: str
    screen_stats: ScreenStats | None = None

    def __post_init__(self) -> None:
        _validate_edge_structure(self.edge_index, self.edge_tier)


def _y_test_digest(y_test: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y_test, dtype=np.float64).tobytes()).hexdigest()


def _array_or_tensor_bytes(h: hashlib._Hash, name: str, value: np.ndarray | Tensor | None) -> None:
    h.update(name.encode())
    if value is None:
        h.update(b":NONE;")
        return
    arr = value.detach().cpu().numpy() if isinstance(value, Tensor) else np.asarray(value)
    contig = np.ascontiguousarray(arr)
    h.update(f":{contig.dtype.str}:{contig.shape}:".encode())
    h.update(contig.tobytes())


@dataclass(frozen=True)
class _FoldInputs:
    x_train: Tensor
    x_test: Tensor
    f_train: np.ndarray
    f_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    oracle_train: np.ndarray
    oracle_test: np.ndarray
    planted_test: np.ndarray
    edge_index: Tensor
    edge_tier: Tensor
    edge_is_true: Tensor
    edge_is_fallback: Tensor
    edge_q: Tensor | None
    edge_sign: Tensor | None
    kind: str
    generator: str
    screen_stats: ScreenStats | None = None


def _build_fold(parts: _FoldInputs) -> GraphFold:
    y_test_f64 = np.ascontiguousarray(parts.y_test, dtype=np.float64)
    y_sha = _y_test_digest(y_test_f64)
    h = hashlib.sha256()
    h.update(f"generator={parts.generator};kind={parts.kind};".encode())
    for name, val in (
        ("x_train", parts.x_train),
        ("x_test", parts.x_test),
        ("f_train", parts.f_train),
        ("f_test", parts.f_test),
        ("y_train", parts.y_train),
        ("y_test", y_test_f64),
        ("oracle_train", parts.oracle_train),
        ("oracle_test", parts.oracle_test),
        ("planted_test", parts.planted_test),
        ("edge_index", parts.edge_index),
        ("edge_tier", parts.edge_tier),
        ("edge_is_true", parts.edge_is_true),
        ("edge_is_fallback", parts.edge_is_fallback),
        ("edge_q", parts.edge_q),
        ("edge_sign", parts.edge_sign),
    ):
        _array_or_tensor_bytes(h, name, val)
    return GraphFold(
        x_train=parts.x_train,
        x_test=parts.x_test,
        f_train=parts.f_train,
        f_test=parts.f_test,
        y_train=parts.y_train,
        y_test=y_test_f64,
        oracle_train=parts.oracle_train,
        oracle_test=parts.oracle_test,
        planted_test=parts.planted_test,
        edge_index=parts.edge_index,
        edge_tier=parts.edge_tier,
        edge_is_true=parts.edge_is_true,
        edge_is_fallback=parts.edge_is_fallback,
        edge_q=parts.edge_q,
        edge_sign=parts.edge_sign,
        kind=parts.kind,
        generator=parts.generator,
        fold_sha256=h.hexdigest(),
        y_test_sha256=y_sha,
        screen_stats=parts.screen_stats,
    )


def heldout_sha256(fold: GraphFold) -> str:
    """SHA-256 over the ordered held-out inputs and targets (used to pair cross-B contrasts)."""
    h = hashlib.sha256()
    h.update(f"generator={fold.generator};kind={fold.kind};".encode())
    for name, val in (
        ("x_test", fold.x_test),
        ("f_test", fold.f_test),
        ("y_test", np.ascontiguousarray(fold.y_test, dtype=np.float64)),
    ):
        _array_or_tensor_bytes(h, name, val)
    return h.hexdigest()


def oracle_predict(fold: GraphFold) -> np.ndarray:
    """Train-only OLS on ``[1, f_train, oracle_train]`` evaluated on the test rows."""
    a = np.column_stack([np.ones(len(fold.y_train)), fold.f_train, fold.oracle_train])
    coef = np.linalg.lstsq(a, fold.y_train, rcond=None)[0]
    b = np.column_stack([np.ones(len(fold.y_test)), fold.f_test, fold.oracle_test])
    return b @ coef


def oracle_mse(fold: GraphFold) -> float:
    return syn._mse(oracle_predict(fold), fold.y_test)


def ols_start_predict(fold: GraphFold) -> np.ndarray:
    """Train-only OLS on ``[1, f_train]`` evaluated on the test rows."""
    a = np.column_stack([np.ones(len(fold.y_train)), fold.f_train])
    coef = np.linalg.lstsq(a, fold.y_train, rcond=None)[0]
    b = np.column_stack([np.ones(len(fold.y_test)), fold.f_test])
    return b @ coef


def ols_start_mse(fold: GraphFold) -> float:
    return syn._mse(ols_start_predict(fold), fold.y_test)


def from_d066(fold: syn.Fold) -> GraphFold:
    """Wrap an unchanged ``d066_synthetic.Fold`` as a ``known1hop`` ``GraphFold``."""
    if fold.kind not in _D066_KIND_TO_REGIME:
        raise ValueError(f"unknown d066 fold kind {fold.kind!r}")
    regime = _D066_KIND_TO_REGIME[fold.kind]
    return _build_fold(_FoldInputs(
        x_train=fold.x_train,
        x_test=fold.x_test,
        f_train=fold.f_train,
        f_test=fold.f_test,
        y_train=fold.y_train,
        y_test=fold.y_test,
        oracle_train=fold.nbr_train[:, None],
        oracle_test=fold.nbr_test[:, None],
        planted_test=syn.COEF[fold.kind] * fold.nbr_test,
        edge_index=torch.tensor([[syn.NBR], [syn.CPI]], dtype=torch.int64),
        edge_tier=torch.zeros(1, dtype=torch.int64),
        edge_is_true=torch.tensor([fold.kind != "noise"], dtype=torch.bool),
        edge_is_fallback=torch.zeros(1, dtype=torch.bool),
        edge_q=None,
        edge_sign=None,
        kind=regime,
        generator="known1hop",
    ))


def _calendar(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    month = rng.integers(0, 12, n)
    ang = 2 * np.pi * month / 12
    return np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)


def _head_columns(
    s: np.ndarray,
    sin1: np.ndarray,
    cos1: np.ndarray,
    sin2: np.ndarray,
    cos2: np.ndarray,
) -> np.ndarray:
    return np.column_stack([
        s[:, -1], s[:, -2], s[:, -3], s[:, -7], s[:, -13], s[:, -12:].std(1),
        sin1, cos1, sin2, cos2,
    ])


def _draw_two_hop_split(
    rng: np.random.Generator, n: int, coef: float
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = rng.standard_normal((n, syn.T, syn.N, syn.FEATURES))
    s = syn._ar1(rng, n, syn.T, 0.8)
    g1 = syn._ar1(rng, n, syn.T, 0.9)
    g2 = syn._ar1(rng, n, syn.T, 0.9)
    g3 = syn._ar1(rng, n, syn.T, 0.9)
    sin1, cos1, sin2, cos2 = _calendar(rng, n)

    x[:, :, syn.CPI, 0] = s
    for ch, v in zip(range(2, 6), (sin1, cos1, sin2, cos2), strict=True):
        x[:, :, syn.CPI, ch] = v[:, None]
    # Nodes 1-3 (parents P1-P3) stay iid N(0, 1); nodes 4-6 (grandparents G1-G3) carry AR(1) rho 0.9.
    x[:, :, 4, 0] = g1
    x[:, :, 5, 0] = g2
    x[:, :, 6, 0] = g3
    x[:, :, :, 1] = 1.0

    planted = coef * (g1[:, -1] + g2[:, -1])
    # Zero self-lag: CPI own-history s_T has coefficient 0 in y.
    y = 0.5 * sin1 + 0.3 * cos1 + planted + np.sqrt(syn.NOISE_VAR) * rng.standard_normal(n)
    feats = _head_columns(s, sin1, cos1, sin2, cos2)
    oracle = np.column_stack([g1[:, -1], g2[:, -1]])
    return torch.tensor(x, dtype=torch.float32), feats, y, oracle, planted


def make_two_hop_fold(
    seed: int,
    kind: str,
    *,
    n_train: int = syn.B,
    n_test: int = syn.N_TEST,
) -> GraphFold:
    """Two-hop zero-self-lag fold with planted core/candidate tiers and a decoy path."""
    if kind not in TWOHOP_COEF:
        raise ValueError(f"unknown twohop kind {kind!r}")
    coef = TWOHOP_COEF[kind]
    rng_train = np.random.default_rng(stream_seed("twohop:train", seed))
    rng_test = np.random.default_rng(stream_seed("twohop:test", seed))
    x_tr, f_tr, y_tr, o_tr, _ = _draw_two_hop_split(rng_train, n_train, coef)
    x_te, f_te, y_te, o_te, planted_te = _draw_two_hop_split(rng_test, n_test, coef)

    is_signal = kind != "noise"
    # Sorted by (src, dst): P1->CPI, P2->CPI, P3->CPI, G1->P1, G2->P2, G3->P3.
    edges = (
        (1, 0, TIER_CORE, is_signal),
        (2, 0, TIER_CORE, is_signal),
        (3, 0, TIER_CANDIDATE, False),
        (4, 1, TIER_CORE, is_signal),
        (5, 2, TIER_CANDIDATE, is_signal),
        (6, 3, TIER_CANDIDATE, False),
    )
    edge_index = torch.tensor([[e[0] for e in edges], [e[1] for e in edges]], dtype=torch.int64)
    edge_tier = torch.tensor([e[2] for e in edges], dtype=torch.int64)
    edge_is_true = torch.tensor([e[3] for e in edges], dtype=torch.bool)
    edge_is_fallback = torch.zeros(len(edges), dtype=torch.bool)
    return _build_fold(_FoldInputs(
        x_train=x_tr,
        x_test=x_te,
        f_train=f_tr,
        f_test=f_te,
        y_train=y_tr,
        y_test=y_te,
        oracle_train=o_tr,
        oracle_test=o_te,
        planted_test=planted_te,
        edge_index=edge_index,
        edge_tier=edge_tier,
        edge_is_true=edge_is_true,
        edge_is_fallback=edge_is_fallback,
        edge_q=None,
        edge_sign=None,
        kind=kind,
        generator="twohop",
    ))


def edges_for(
    fold: GraphFold,
    tiers: str,
    *,
    cut: AbstractSet[tuple[int, int]] = frozenset(),
) -> GraphEdges:
    """Project a fold's edges into the requested tiering mode and remove any cut edges."""
    if tiers not in VALID_TIERS:
        raise ValueError(f"unknown tiers mode {tiers!r}")
    _validate_edge_structure(fold.edge_index, fold.edge_tier)

    n_edges = int(fold.edge_index.shape[1])
    if tiers in ("single", "merged20", "two"):
        mask = torch.ones(n_edges, dtype=torch.bool)
    elif tiers == "core":
        mask = fold.edge_tier == TIER_CORE
    else:  # merged10
        if fold.edge_q is None:
            raise ValueError("tiers='merged10' requires a fold with q-values")
        mask = fold.edge_q <= 0.10
        if not bool(mask.any()):
            mask = fold.edge_is_fallback.clone()

    if cut:
        keep_cut = torch.tensor(
            [
                (int(fold.edge_index[0, i]), int(fold.edge_index[1, i])) not in cut
                for i in range(n_edges)
            ],
            dtype=torch.bool,
        )
        mask = mask & keep_cut

    edge_index = fold.edge_index[:, mask].clone()
    if tiers == "two":
        edge_type = fold.edge_tier[mask].clone()
    else:
        edge_type = torch.zeros(int(edge_index.shape[1]), dtype=torch.int64)
    edge_q = None if fold.edge_q is None else fold.edge_q[mask].clone()
    edge_sign = None if fold.edge_sign is None else fold.edge_sign[mask].clone()
    return GraphEdges(edge_index, edge_type, edge_q, edge_sign)


def bh_adjust(p: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (q-values), clipped to [0, 1]."""
    p_arr = np.asarray(p, dtype=np.float64)
    if p_arr.ndim != 1:
        raise ValueError(f"bh_adjust expects a 1-D array, got shape {p_arr.shape}")
    if p_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)) or bool(np.any((p_arr < 0.0) | (p_arr > 1.0))):
        raise ValueError("p-values must be finite and in [0, 1]")
    m = p_arr.size
    order = np.argsort(p_arr, kind="mergesort")
    scaled = p_arr[order] * (m / np.arange(1, m + 1, dtype=np.float64))
    adjusted = np.clip(np.minimum.accumulate(scaled[::-1])[::-1], 0.0, 1.0)
    q = np.empty_like(adjusted)
    q[order] = adjusted
    return q


def residualise_on_head(f_train: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OLS residual of ``target`` (1-D or 2-D) on ``[1, f_train]``."""
    design = np.column_stack([np.ones(len(f_train), dtype=np.float64), f_train])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return np.asarray(target, dtype=np.float64) - design @ coef


def conditional_t_stats(
    resid_train: np.ndarray, cand_resid_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided conditional t-statistics and p-values (df = B - 12) for each candidate column."""
    r_y = np.asarray(resid_train, dtype=np.float64)
    r_c = np.asarray(cand_resid_train, dtype=np.float64)
    if r_y.ndim != 1 or r_c.ndim != 2 or r_c.shape[0] != r_y.shape[0]:
        raise ValueError(f"incompatible shapes resid_train={r_y.shape}, cand_resid_train={r_c.shape}")
    if not (np.all(np.isfinite(r_y)) and np.all(np.isfinite(r_c))):
        raise ValueError("resid_train and cand_resid_train must contain only finite values")
    df = int(r_y.shape[0]) - 12
    if df <= 0:
        raise ValueError(f"df = B - 12 must be positive, got B={r_y.shape[0]}")

    ss_c = np.sum(r_c * r_c, axis=0)
    safe_ss = np.where(ss_c > 0.0, ss_c, 1.0)
    beta = np.where(ss_c > 0.0, (r_c.T @ r_y) / safe_ss, 0.0)
    err = r_y[:, None] - r_c * beta[None, :]
    rss = np.sum(err * err, axis=0)
    se2 = (rss / df) / safe_ss

    t_stat = np.zeros(r_c.shape[1], dtype=np.float64)
    finite_mask = (ss_c > 0.0) & (se2 > 0.0)
    t_stat[finite_mask] = beta[finite_mask] / np.sqrt(se2[finite_mask])
    exact_mask = (ss_c > 0.0) & (se2 == 0.0) & (beta != 0.0)
    t_stat[exact_mask] = np.sign(beta[exact_mask]) * np.inf
    p_vals = 2.0 * scipy_stats.t.sf(np.abs(t_stat), df)
    return t_stat, p_vals


class TierScreen(NamedTuple):
    q: np.ndarray
    sign: np.ndarray
    core: tuple[int, ...]
    candidate: tuple[int, ...]
    fallback: int | None


def _screen_stats_from_t_p(t_stat: np.ndarray, p_vals: np.ndarray) -> ScreenStats:
    t_arr = np.ascontiguousarray(t_stat, dtype=np.float64)
    p_arr = np.ascontiguousarray(p_vals, dtype=np.float64)
    q_arr = np.ascontiguousarray(bh_adjust(p_arr), dtype=np.float64)
    sign_arr = np.ascontiguousarray(np.sign(t_arr), dtype=np.float64)
    candidates = tuple(range(1, int(t_arr.shape[0]) + 1))
    h = hashlib.sha256()
    h.update(f"candidates={candidates};".encode())
    for name, arr in (("t", t_arr), ("p", p_arr), ("q", q_arr), ("sign", sign_arr)):
        _array_or_tensor_bytes(h, name, arr)
    return ScreenStats(
        candidates=candidates,
        t_stat=t_arr,
        p_val=p_arr,
        q_val=q_arr,
        sign=sign_arr,
        sha256=h.hexdigest(),
    )


def _tiers_from_stats(stats: ScreenStats) -> TierScreen:
    core = tuple(i for i in range(len(stats.q_val)) if stats.q_val[i] <= 0.05)
    if core:
        fallback: int | None = None
        candidate = tuple(i for i in range(len(stats.q_val)) if 0.05 < stats.q_val[i] <= 0.20)
    else:
        fallback = int(np.argmin(stats.p_val))
        candidate = tuple(i for i in range(len(stats.q_val)) if 0.05 < stats.q_val[i] <= 0.20 and i != fallback)
    return TierScreen(q=stats.q_val, sign=stats.sign, core=core, candidate=candidate, fallback=fallback)


def compute_screen_stats(
    f_train: np.ndarray, y_train: np.ndarray, cand_train: np.ndarray
) -> ScreenStats:
    """Compute train-only ``ScreenStats`` for all candidate columns from one ``conditional_t_stats`` call."""
    resid_y = residualise_on_head(f_train, y_train)
    resid_c = residualise_on_head(f_train, cand_train)
    t_stat, p_vals = conditional_t_stats(resid_y, resid_c)
    return _screen_stats_from_t_p(t_stat, p_vals)


def screen_tiers(resid_train: np.ndarray, cand_resid_train: np.ndarray) -> TierScreen:
    """BH tier screen over train-only residuals: core (q <= .05), candidate (.05 < q <= .20), or fallback."""
    t_stat, p_vals = conditional_t_stats(resid_train, cand_resid_train)
    return _tiers_from_stats(_screen_stats_from_t_p(t_stat, p_vals))


def build_screened_edges(
    screen: TierScreen, beta: np.ndarray
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Assemble sorted edge tensors from a ``TierScreen`` (candidate column ``i`` maps to node ``i + 1``)."""
    rows: list[tuple[int, int, int, bool, bool, float, float]] = []
    if screen.fallback is None:
        rows.extend(
            (
                idx + 1, syn.CPI, TIER_CORE, bool(beta[idx] != 0.0), False,
                float(screen.q[idx]), float(screen.sign[idx]),
            )
            for idx in screen.core
        )
    else:
        idx = screen.fallback
        rows.append((
            idx + 1, syn.CPI, TIER_CORE, bool(beta[idx] != 0.0), True,
            float(screen.q[idx]), float(screen.sign[idx]),
        ))
    rows.extend(
        (
            idx + 1, syn.CPI, TIER_CANDIDATE, bool(beta[idx] != 0.0), False,
            float(screen.q[idx]), float(screen.sign[idx]),
        )
        for idx in screen.candidate
    )
    rows.sort(key=lambda r: (r[0], r[1]))
    edge_index = torch.tensor([[r[0] for r in rows], [r[1] for r in rows]], dtype=torch.int64)
    edge_tier = torch.tensor([r[2] for r in rows], dtype=torch.int64)
    edge_is_true = torch.tensor([r[3] for r in rows], dtype=torch.bool)
    edge_is_fallback = torch.tensor([r[4] for r in rows], dtype=torch.bool)
    edge_q = torch.tensor([r[5] for r in rows], dtype=torch.float64)
    edge_sign = torch.tensor([r[6] for r in rows], dtype=torch.float64)
    return edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign


def _screened_beta(kind: str) -> np.ndarray:
    beta = np.zeros(syn.N - 1, dtype=np.float64)
    if kind == "noise":
        return beta
    if kind == "moderate":
        beta[:6] = 0.22
        return beta
    if kind == "strong":
        beta[:6] = 0.22
        beta[6] = 1.0
        return beta
    raise ValueError(f"unknown screened kind {kind!r}")


def _draw_screened_split(
    rng: np.random.Generator, n: int, beta: np.ndarray
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = rng.standard_normal((n, syn.T, syn.N, syn.FEATURES))
    s = syn._ar1(rng, n, syn.T, 0.8)
    x[:, :, syn.CPI, 0] = s
    for j in range(1, syn.N):
        x[:, :, j, 0] = syn._ar1(rng, n, syn.T, 0.9)
    sin1, cos1, sin2, cos2 = _calendar(rng, n)
    for ch, v in zip(range(2, 6), (sin1, cos1, sin2, cos2), strict=True):
        x[:, :, syn.CPI, ch] = v[:, None]
    x[:, :, :, 1] = 1.0

    cand_t = x[:, -1, 1:, 0].copy()
    planted = cand_t @ beta
    y = 0.7 * s[:, -1] + 0.5 * sin1 + 0.3 * cos1 + planted + np.sqrt(syn.NOISE_VAR) * rng.standard_normal(n)
    feats = _head_columns(s, sin1, cos1, sin2, cos2)
    true_cols = np.flatnonzero(beta != 0.0)
    oracle = cand_t[:, true_cols]
    return torch.tensor(x, dtype=torch.float32), feats, y, oracle, planted, cand_t


def make_screened_fold(
    seed: int,
    kind: str,
    *,
    n_train: int = syn.B,
    n_test: int = syn.N_TEST,
) -> GraphFold:
    """Frozen BH-screened two-tier fold with train-only screening and fallback rule."""
    beta = _screened_beta(kind)
    rng_train = np.random.default_rng(stream_seed("screened:train", seed))
    rng_test = np.random.default_rng(stream_seed("screened:test", seed))
    x_tr, f_tr, y_tr, o_tr, _, cand_tr = _draw_screened_split(rng_train, n_train, beta)
    x_te, f_te, y_te, o_te, planted_te, _ = _draw_screened_split(rng_test, n_test, beta)

    stats = compute_screen_stats(f_tr, y_tr, cand_tr)
    screen = _tiers_from_stats(stats)
    edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign = build_screened_edges(
        screen, beta
    )
    return _build_fold(_FoldInputs(
        x_train=x_tr,
        x_test=x_te,
        f_train=f_tr,
        f_test=f_te,
        y_train=y_tr,
        y_test=y_te,
        oracle_train=o_tr,
        oracle_test=o_te,
        planted_test=planted_te,
        edge_index=edge_index,
        edge_tier=edge_tier,
        edge_is_true=edge_is_true,
        edge_is_fallback=edge_is_fallback,
        edge_q=edge_q,
        edge_sign=edge_sign,
        kind=kind,
        generator="screened",
        screen_stats=stats,
    ))


def select_false_edge_nulls(
    f_train: np.ndarray, y_train: np.ndarray, null_cand_train: np.ndarray
) -> tuple[int, ...]:
    """Return the sorted node IDs (in 2..29) of the three null candidates with largest |t| on train rows."""
    resid_y = residualise_on_head(f_train, y_train)
    resid_nulls = residualise_on_head(f_train, null_cand_train)
    t_stat, _ = conditional_t_stats(resid_y, resid_nulls)
    top3 = np.argsort(-np.abs(t_stat), kind="mergesort")[:3]
    return tuple(sorted(int(idx) + 2 for idx in top3))


def _draw_false_edge_split(
    rng: np.random.Generator, n: int, coef: float, nbr_rho: float
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = rng.standard_normal((n, syn.T, syn.N, syn.FEATURES))
    s = syn._ar1(rng, n, syn.T, 0.8)
    nbr = syn._ar1(rng, n, syn.T, nbr_rho)
    x[:, :, syn.CPI, 0] = s
    x[:, :, syn.NBR, 0] = nbr
    for j in range(2, syn.N):
        x[:, :, j, 0] = syn._ar1(rng, n, syn.T, 0.9)
    sin1, cos1, sin2, cos2 = _calendar(rng, n)
    for ch, v in zip(range(2, 6), (sin1, cos1, sin2, cos2), strict=True):
        x[:, :, syn.CPI, ch] = v[:, None]
    x[:, :, :, 1] = 1.0

    nbr_t = nbr[:, -1].copy()
    null_t = x[:, -1, 2:, 0].copy()
    planted = coef * nbr_t
    y = 0.7 * s[:, -1] + 0.5 * sin1 + 0.3 * cos1 + planted + np.sqrt(syn.NOISE_VAR) * rng.standard_normal(n)
    feats = _head_columns(s, sin1, cos1, sin2, cos2)
    return torch.tensor(x, dtype=torch.float32), feats, y, nbr_t[:, None], planted, null_t


def make_false_edge_fold(
    seed: int,
    kind: str,
    *,
    n_train: int = syn.B,
    n_test: int = syn.N_TEST,
) -> GraphFold:
    """True neighbour (node 1) plus the three highest-|t| null candidates into CPI in relation 0."""
    if kind not in ("noise", "moderate", "strong"):
        raise ValueError(f"unknown falseedge kind {kind!r}")
    d066_kind = "signal" if kind == "moderate" else kind
    coef = syn.COEF[d066_kind]
    nbr_rho = syn.NBR_RHO[d066_kind]

    rng_train = np.random.default_rng(stream_seed("falseedge:train", seed))
    rng_test = np.random.default_rng(stream_seed("falseedge:test", seed))
    x_tr, f_tr, y_tr, o_tr, _, null_tr = _draw_false_edge_split(rng_train, n_train, coef, nbr_rho)
    x_te, f_te, y_te, o_te, planted_te, _ = _draw_false_edge_split(rng_test, n_test, coef, nbr_rho)

    null_nodes = select_false_edge_nulls(f_tr, y_tr, null_tr)
    sources = (syn.NBR, *null_nodes)
    edge_index = torch.tensor([list(sources), [syn.CPI] * 4], dtype=torch.int64)
    edge_tier = torch.zeros(4, dtype=torch.int64)
    edge_is_true = torch.tensor([kind != "noise", False, False, False], dtype=torch.bool)
    edge_is_fallback = torch.zeros(4, dtype=torch.bool)
    return _build_fold(_FoldInputs(
        x_train=x_tr,
        x_test=x_te,
        f_train=f_tr,
        f_test=f_te,
        y_train=y_tr,
        y_test=y_te,
        oracle_train=o_tr,
        oracle_test=o_te,
        planted_test=planted_te,
        edge_index=edge_index,
        edge_tier=edge_tier,
        edge_is_true=edge_is_true,
        edge_is_fallback=edge_is_fallback,
        edge_q=None,
        edge_sign=None,
        kind=kind,
        generator="falseedge",
    ))


class BandCheck(NamedTuple):
    name: str
    observed: float
    lower: float | None
    upper: float | None
    passed: bool


@dataclass(frozen=True)
class ScreenCheckResult:
    seeds: tuple[int, ...]
    n_seeds: int
    discoveries: dict[str, dict[str, Any]]
    fallback: dict[str, dict[str, Any]]
    band_checks: tuple[BandCheck, ...]
    all_passed: bool
    generator_out_of_band: bool


def _check_band(name: str, observed: float, lower: float | None, upper: float | None) -> BandCheck:
    ok_low = True if lower is None else observed >= lower
    ok_high = True if upper is None else observed <= upper
    return BandCheck(name=name, observed=observed, lower=lower, upper=upper, passed=ok_low and ok_high)


@dataclass
class _RegimeAccumulator:
    true_nodes: tuple[int, ...]
    any_q05: int = 0
    any_q10: int = 0
    any_q20: int = 0
    n_fallback: int = 0
    fallback_true: int = 0
    parent_core: dict[int, int] = field(default_factory=dict)
    parent_cand: dict[int, int] = field(default_factory=dict)
    parent_q_slice: dict[int, int] = field(default_factory=dict)
    fdp_slices: dict[str, list[float]] = field(default_factory=dict)
    per_seed: list[dict[str, Any]] = field(default_factory=list)


def _accumulate_screen_fold(
    acc: _RegimeAccumulator, fold: GraphFold, regime: str, seed: int
) -> None:
    if fold.edge_q is None:
        raise ValueError(f"screened fold for seed {seed} ({regime}) is missing edge_q")
    q_np = fold.edge_q.numpy()
    src_np = fold.edge_index[0].numpy()
    tier_np = fold.edge_tier.numpy()
    true_np = fold.edge_is_true.numpy()
    fb_np = fold.edge_is_fallback.numpy()

    m05 = q_np <= 0.05
    m10 = q_np <= 0.10
    m20 = q_np <= 0.20
    m05_20 = (q_np > 0.05) & (q_np <= 0.20)

    acc.any_q05 += int(bool(m05.any()))
    acc.any_q10 += int(bool(m10.any()))
    acc.any_q20 += int(bool(m20.any()))

    seed_slices: dict[str, dict[str, int]] = {}
    for key, mask in (("q05", m05), ("q10", m10), ("q20", m20), ("q05_20", m05_20)):
        count = int(mask.sum())
        true_count = int(true_np[mask].sum())
        seed_slices[key] = {"discoveries": count, "true_discoveries": true_count}
        acc.fdp_slices[key].append(0.0 if count == 0 else float(count - true_count) / count)

    is_fallback = bool(fb_np.any())
    if is_fallback:
        acc.n_fallback += 1
        fb_idx = int(np.flatnonzero(fb_np)[0])
        if int(src_np[fb_idx]) in set(acc.true_nodes):
            acc.fallback_true += 1

    acc.per_seed.append({
        "seed": int(seed),
        "is_fallback": is_fallback,
        "n_true_parents": len(acc.true_nodes),
        "slices": seed_slices,
    })

    core_nodes = {int(s) for s in src_np[m05]}
    cand_nodes = {int(s) for s in src_np[tier_np == TIER_CANDIDATE]}
    q_slice_nodes = {int(s) for s in src_np[m05_20]}
    for node in acc.true_nodes:
        acc.parent_core[node] += int(node in core_nodes)
        acc.parent_cand[node] += int(node in cand_nodes)
        acc.parent_q_slice[node] += int(node in q_slice_nodes)


def _screen_regime_stats(
    regime: str, seed_tuple: tuple[int, ...]
) -> tuple[dict[str, Any], dict[str, Any]]:
    true_nodes = () if regime == "noise" else (
        tuple(range(1, 7)) if regime == "moderate" else tuple(range(1, 8))
    )
    acc = _RegimeAccumulator(
        true_nodes=true_nodes,
        parent_core=dict.fromkeys(true_nodes, 0),
        parent_cand=dict.fromkeys(true_nodes, 0),
        parent_q_slice=dict.fromkeys(true_nodes, 0),
        fdp_slices={"q05": [], "q10": [], "q20": [], "q05_20": []},
    )
    for seed in seed_tuple:
        # Train and test use independent streams, so n_test=1 yields the identical screen without wasted work.
        fold = make_screened_fold(seed, regime, n_test=1)
        _accumulate_screen_fold(acc, fold, regime, seed)

    n_seeds = len(seed_tuple)
    disc_entry: dict[str, Any] = {
        "p_any_q05": acc.any_q05 / n_seeds,
        "p_any_q10": acc.any_q10 / n_seeds,
        "p_any_q20": acc.any_q20 / n_seeds,
        "mean_fdp": {k: float(np.mean(v)) for k, v in acc.fdp_slices.items()},
        "parents": {
            node: {
                "core_rate": acc.parent_core[node] / n_seeds,
                "candidate_rate": acc.parent_cand[node] / n_seeds,
                "q_slice_rate": acc.parent_q_slice[node] / n_seeds,
            }
            for node in true_nodes
        },
        "per_seed": acc.per_seed,
    }
    fb_entry: dict[str, Any] = {
        "n_folds": n_seeds,
        "n_fallback": acc.n_fallback,
        "fallback_share": acc.n_fallback / n_seeds,
        "fallback_true_count": acc.fallback_true,
        "fallback_true_share": (acc.fallback_true / acc.n_fallback) if acc.n_fallback else float("nan"),
    }
    return disc_entry, fb_entry


def _screen_band_checks(
    discoveries: dict[str, dict[str, Any]], fallback: dict[str, dict[str, Any]]
) -> tuple[BandCheck, ...]:
    checks: list[BandCheck] = [
        _check_band("noise_any_q05", discoveries["noise"]["p_any_q05"], None, 0.09),
        _check_band("noise_any_q20", discoveries["noise"]["p_any_q20"], None, 0.275),
        _check_band("noise_fallback_share", fallback["noise"]["fallback_share"], 0.91, None),
    ]
    for node in range(1, 7):
        p_stats = discoveries["moderate"]["parents"][node]
        checks.append(_check_band(f"moderate_parent_{node}_core", p_stats["core_rate"], 0.15, 0.60))
        checks.append(_check_band(f"moderate_parent_{node}_candidate", p_stats["candidate_rate"], 0.15, 0.50))
    checks.append(
        _check_band("strong_parent_7_core", discoveries["strong"]["parents"][7]["core_rate"], 0.95, None)
    )
    return tuple(checks)


def run_screen_check(seeds: Sequence[int] = SCREEN_CHECK_SEEDS) -> ScreenCheckResult:
    """No-fit screen check over ``SCREEN_CHECK_SEEDS`` producing discovery/fallback tables and band checks."""
    seed_tuple = tuple(int(s) for s in seeds)
    n_seeds = len(seed_tuple)
    if n_seeds == 0:
        raise ValueError("seeds must be non-empty")

    discoveries: dict[str, dict[str, Any]] = {}
    fallback: dict[str, dict[str, Any]] = {}
    for regime in ("noise", "moderate", "strong"):
        discoveries[regime], fallback[regime] = _screen_regime_stats(regime, seed_tuple)

    band_checks = _screen_band_checks(discoveries, fallback)
    all_passed = all(c.passed for c in band_checks)
    return ScreenCheckResult(
        seeds=seed_tuple,
        n_seeds=n_seeds,
        discoveries=discoveries,
        fallback=fallback,
        band_checks=band_checks,
        all_passed=all_passed,
        generator_out_of_band=not all_passed,
    )


def format_screen_check(result: ScreenCheckResult) -> str:
    """Format the two screen-check tables (Discoveries, Fallback) and band checks as Markdown."""
    lines: list[str] = [
        f"# Screen Check (`n_seeds={result.n_seeds}`, seeds `{result.seeds[0]}..{result.seeds[-1]}`)",
        "",
        f"Overall: `{'PASS' if result.all_passed else 'OUT_OF_BAND'}` "
        f"(`generator_out_of_band={result.generator_out_of_band}`)",
        "",
        "## Table 1: Discoveries",
        "",
        "| Regime | Item | Core (`q <= .05`) | Candidate (tier 1) | Raw `(.05, .20]` | Any `q <= .20` |",
        "|---|---|---:|---:|---:|---:|",
        f"| noise | any discovery | {result.discoveries['noise']['p_any_q05']:.4f} | — | — | "
        f"{result.discoveries['noise']['p_any_q20']:.4f} |",
    ]
    for regime in ("moderate", "strong"):
        for node, stats in result.discoveries[regime]["parents"].items():
            lines.append(
                f"| {regime} | node {node} | {stats['core_rate']:.4f} | "
                f"{stats['candidate_rate']:.4f} | {stats['q_slice_rate']:.4f} | — |"
            )

    lines.extend([
        "",
        "## Table 2: Fallback",
        "",
        "| Regime | Folds | Fallback folds | Fallback share | Fallback is true parent | True-parent share (of fallback) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for regime in ("noise", "moderate", "strong"):
        fb = result.fallback[regime]
        true_share = "n/a" if np.isnan(fb["fallback_true_share"]) else f"{fb['fallback_true_share']:.4f}"
        lines.append(
            f"| {regime} | {fb['n_folds']} | {fb['n_fallback']} | {fb['fallback_share']:.4f} | "
            f"{fb['fallback_true_count']} | {true_share} |"
        )

    lines.extend([
        "",
        "## Band Checks",
        "",
        "| Check | Observed | Band | Status |",
        "|---|---:|---|---|",
    ])
    for c in result.band_checks:
        if c.lower is not None and c.upper is not None:
            band = f"[{c.lower}, {c.upper}]"
        elif c.lower is not None:
            band = f">= {c.lower}"
        else:
            band = f"<= {c.upper}"
        lines.append(f"| {c.name} | {c.observed:.4f} | {band} | {'PASS' if c.passed else 'MISS'} |")
    return "\n".join(lines) + "\n"


def frozen_edge_universe(generator: str, n_nodes: int = syn.N) -> dict[int, tuple[int, ...]]:
    """Frozen per-target source universe for A3 graph controls (Section 7.7)."""
    if generator in ("screened", "nonlin", "known1hop", "falseedge"):
        return {syn.CPI: tuple(range(1, n_nodes))}
    if generator == "twohop":
        return {tgt: tuple(src for src in range(n_nodes) if src != tgt) for tgt in range(4)}
    raise ValueError(f"unknown generator {generator!r}")


def random_edge_permutations(
    generator: str,
    regime: str,
    seed: int,
    draw: int,
    *,
    n_nodes: int = syn.N,
) -> dict[int, tuple[int, ...]]:
    """Label-free full permutation of each target's frozen universe per ``(generator, regime, seed, draw)``."""
    universe = frozen_edge_universe(generator, n_nodes)
    rng = np.random.default_rng(stream_seed(f"draw:{generator}:{regime}:{draw}", seed))
    return {
        tgt: tuple(int(v) for v in rng.permutation(universe[tgt]))
        for tgt in sorted(universe)
    }


def top_k_sources(stats: ScreenStats, k: int) -> tuple[int, ...]:
    """CPI's ``k`` largest ``|t|`` candidate nodes; ties (including ``±inf``) broken by lower index."""
    if k < 1 or k > len(stats.candidates):
        raise ValueError(f"k must be in [1, {len(stats.candidates)}], got {k}")
    order = np.argsort(-np.abs(stats.t_stat), kind="mergesort")[:k]
    return tuple(stats.candidates[int(idx)] for idx in order)


def true_edge_pairs(generator: str, regime: str) -> tuple[tuple[int, int], ...]:
    """Planted edges from the generator's true signal definition (never ``fold.edge_is_true``)."""
    if regime == "noise":
        return ()
    if generator == "screened":
        beta = _screened_beta(regime)
        return tuple((int(idx) + 1, syn.CPI) for idx in np.flatnonzero(beta != 0.0))
    if generator == "nonlin":
        if regime == "moderate":
            return tuple((node, syn.CPI) for node in range(1, 6))
        if regime == "strong":
            return tuple((node, syn.CPI) for node in range(1, 7))
        raise ValueError(f"unknown nonlin regime {regime!r}")
    if generator == "twohop":
        return ((1, 0), (2, 0), (4, 1), (5, 2))
    if generator in ("known1hop", "falseedge"):
        return ((syn.NBR, syn.CPI),)
    raise ValueError(f"unknown generator {generator!r}")


def _assemble_single_rel_edges(
    pairs: Sequence[tuple[int, int]],
    *,
    cut: AbstractSet[tuple[int, int]],
    screened_like: bool,
    stats: ScreenStats | None,
) -> GraphEdges:
    kept = sorted(p for p in pairs if p not in cut)
    if not kept:
        empty_i = torch.empty((2, 0), dtype=torch.int64)
        empty_t = torch.empty((0,), dtype=torch.int64)
        empty_f = torch.empty((0,), dtype=torch.float64) if screened_like else None
        return GraphEdges(empty_i, empty_t, empty_f, empty_f)
    edge_index = torch.tensor([[p[0] for p in kept], [p[1] for p in kept]], dtype=torch.int64)
    edge_type = torch.zeros(len(kept), dtype=torch.int64)
    if not screened_like:
        return GraphEdges(edge_index, edge_type, None, None)
    if stats is None:
        raise ValueError("screen_stats is required to attach edge_q/edge_sign on screened-like folds")
    edge_q = torch.tensor([float(stats.q_val[src - 1]) for src, _ in kept], dtype=torch.float64)
    edge_sign = torch.tensor([float(stats.sign[src - 1]) for src, _ in kept], dtype=torch.float64)
    return GraphEdges(edge_index, edge_type, edge_q, edge_sign)


def _a3_control_pairs(
    fold: GraphFold,
    edge_set: str,
    *,
    seed: int | None,
    draw: int,
    stats: ScreenStats | None,
) -> list[tuple[int, int]]:
    if edge_set == "true":
        return list(true_edge_pairs(fold.generator, fold.kind))
    if edge_set in ("k2", "k3"):
        if fold.generator not in SCREENED_LIKE_GENERATORS:
            raise ValueError(f"edge_set={edge_set!r} is only defined on screened-like generators")
        if stats is None:
            raise ValueError(f"screen_stats is required for edge_set={edge_set!r}")
        return [(src, syn.CPI) for src in top_k_sources(stats, 2 if edge_set == "k2" else 3)]
    if seed is None:
        raise ValueError(f"seed is required for random edge_set={edge_set!r}")
    perms = random_edge_permutations(fold.generator, fold.kind, seed, draw, n_nodes=int(fold.x_train.shape[2]))
    if edge_set in ("rk2", "rk3"):
        if fold.generator not in SCREENED_LIKE_GENERATORS:
            raise ValueError(f"edge_set={edge_set!r} is only defined on screened-like generators")
        k = 2 if edge_set == "rk2" else 3
        return [(src, syn.CPI) for src in perms[syn.CPI][:k]]
    # edge_set == "rand": take per-target prefix matching this fit's own m graph in-degree.
    m_edges = edges_for(fold, "merged20")
    deg: dict[int, int] = dict.fromkeys(perms, 0)
    for tgt in m_edges.edge_index[1].tolist():
        if int(tgt) in deg:
            deg[int(tgt)] += 1
    return [(src, tgt) for tgt, count in sorted(deg.items()) for src in perms[tgt][:count]]


def edges_for_a3(
    fold: GraphFold,
    edge_set: str,
    *,
    seed: int | None = None,
    draw: int = 0,
    cut: AbstractSet[tuple[int, int]] = frozenset(),
) -> GraphEdges:
    """Resolve any of Amendment A3's 12 ``G`` edge-set levels for ``fold`` (outer or inner split)."""
    if edge_set not in VALID_A3_EDGE_SETS:
        raise ValueError(f"unknown A3 edge_set {edge_set!r}")
    tier_map = {"c": "core", "q": "merged10", "m": "merged20", "t": "two"}
    if edge_set in tier_map:
        return edges_for(fold, tier_map[edge_set], cut=cut)
    screened_like = fold.generator in SCREENED_LIKE_GENERATORS
    stats = fold.screen_stats
    if edge_set in ("none", "zero"):
        return _assemble_single_rel_edges((), cut=cut, screened_like=screened_like, stats=stats)
    pairs = _a3_control_pairs(fold, edge_set, seed=seed, draw=draw, stats=stats)
    return _assemble_single_rel_edges(pairs, cut=cut, screened_like=screened_like, stats=stats)


def build_inner_split_fold(
    fold: GraphFold,
    train_indices: Sequence[int],
    val_indices: Sequence[int],
) -> GraphFold:
    """Rebuild an inner cross-fit split strictly from ``train_indices`` (Section 7.3 anti-leak rule).

    Inner-split candidate and null screens read the stored float32 ``fold.x_train`` tensor (whereas
    outer folds screen their float64 draw arrays so T1 outer folds stay byte-identical).
    """
    tr = np.asarray(train_indices, dtype=np.int64)
    va = np.asarray(val_indices, dtype=np.int64)
    if tr.ndim != 1 or va.ndim != 1 or tr.size == 0 or va.size == 0:
        raise ValueError("train_indices and val_indices must be non-empty 1-D sequences")
    if set(tr.tolist()) & set(va.tolist()):
        raise ValueError("train_indices and val_indices must be disjoint")

    tr_t = torch.tensor(tr, dtype=torch.int64)
    va_t = torch.tensor(va, dtype=torch.int64)
    x_tr = fold.x_train[tr_t].clone()
    x_va = fold.x_train[va_t].clone()
    f_tr = fold.f_train[tr].copy()
    f_va = fold.f_train[va].copy()
    y_tr = fold.y_train[tr].copy()
    y_va = fold.y_train[va].copy()
    o_tr = fold.oracle_train[tr].copy()
    o_va = fold.oracle_train[va].copy()
    planted_va = np.zeros(len(va), dtype=np.float64)

    stats: ScreenStats | None = None
    if fold.generator in SCREENED_LIKE_GENERATORS:
        cand_tr = x_tr[:, -1, 1:, 0].numpy().astype(np.float64)
        stats = compute_screen_stats(f_tr, y_tr, cand_tr)
        screen = _tiers_from_stats(stats)
        beta = (
            _screened_beta(fold.kind)
            if fold.generator == "screened"
            else np.array(
                [1.0 if (i + 1, syn.CPI) in set(true_edge_pairs("nonlin", fold.kind)) else 0.0 for i in range(syn.N - 1)],
                dtype=np.float64,
            )
        )
        edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign = build_screened_edges(screen, beta)
    elif fold.generator == "falseedge":
        null_tr = x_tr[:, -1, 2:, 0].numpy().astype(np.float64)
        null_nodes = select_false_edge_nulls(f_tr, y_tr, null_tr)
        sources = (syn.NBR, *null_nodes)
        edge_index = torch.tensor([list(sources), [syn.CPI] * 4], dtype=torch.int64)
        edge_tier = torch.zeros(4, dtype=torch.int64)
        edge_is_true = torch.tensor([fold.kind != "noise", False, False, False], dtype=torch.bool)
        edge_is_fallback = torch.zeros(4, dtype=torch.bool)
        edge_q = None
        edge_sign = None
    else:
        edge_index = fold.edge_index.clone()
        edge_tier = fold.edge_tier.clone()
        edge_is_true = fold.edge_is_true.clone()
        edge_is_fallback = fold.edge_is_fallback.clone()
        edge_q = None if fold.edge_q is None else fold.edge_q.clone()
        edge_sign = None if fold.edge_sign is None else fold.edge_sign.clone()

    return _build_fold(_FoldInputs(
        x_train=x_tr,
        x_test=x_va,
        f_train=f_tr,
        f_test=f_va,
        y_train=y_tr,
        y_test=y_va,
        oracle_train=o_tr,
        oracle_test=o_va,
        planted_test=planted_va,
        edge_index=edge_index,
        edge_tier=edge_tier,
        edge_is_true=edge_is_true,
        edge_is_fallback=edge_is_fallback,
        edge_q=edge_q,
        edge_sign=edge_sign,
        kind=fold.kind,
        generator=fold.generator,
        screen_stats=stats,
    ))


NONLIN_AMP_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 41))
NONLIN_AMPLITUDES: tuple[float, float] = (0.45, 1.90)


@dataclass(frozen=True)
class NonlinCalibration:
    """Deterministic zero-fit OLS amplitude calibration result for ``nonlin`` (Section 3)."""

    a: float | None
    a_s: float | None
    qualified: bool
    screened_moderate_gain: float
    screened_strong_gain: float
    nonlin_moderate_gain: float | None
    nonlin_strong_gain: float | None
    seeds: tuple[int, ...]


def nonlin_planted_and_oracle(
    cand_t: np.ndarray,
    kind: str,
    *,
    a: float,
    a_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute planted non-linear signal and exact oracle columns on candidate origin values ``c_1..c_29``."""
    arr = np.asarray(cand_t, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 6:
        raise ValueError(f"expected 2-D candidate matrix with >= 6 columns, got shape {arr.shape}")
    n = arr.shape[0]
    if kind == "noise":
        return np.zeros(n, dtype=np.float64), np.empty((n, 0), dtype=np.float64)
    if kind not in ("moderate", "strong"):
        raise ValueError(f"unknown nonlin kind {kind!r}")
    if a <= 0.0:
        raise ValueError(f"nonlin amplitude a must be positive for kind={kind!r}, got {a}")
    h1 = np.maximum(arr[:, 0], 0.0)
    h2 = np.maximum(arr[:, 1], 0.0)
    h3 = np.maximum(arr[:, 2], 0.0)
    prod = arr[:, 3] * arr[:, 4]
    planted = a * (h1 + h2 + h3 + prod)
    if kind == "moderate":
        return planted, np.column_stack([h1, h2, h3, prod])
    if a_s <= 0.0:
        raise ValueError(f"nonlin amplitude a_s must be positive for kind='strong', got {a_s}")
    h6 = np.maximum(arr[:, 5], 0.0)
    return planted + a_s * h6, np.column_stack([h1, h2, h3, prod, h6])


def _draw_nonlin_split(
    rng: np.random.Generator, n: int, kind: str, amplitudes: tuple[float, float]
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = rng.standard_normal((n, syn.T, syn.N, syn.FEATURES))
    s = syn._ar1(rng, n, syn.T, 0.8)
    x[:, :, syn.CPI, 0] = s
    for j in range(1, syn.N):
        x[:, :, j, 0] = syn._ar1(rng, n, syn.T, 0.9)
    sin1, cos1, sin2, cos2 = _calendar(rng, n)
    for ch, v in zip(range(2, 6), (sin1, cos1, sin2, cos2), strict=True):
        x[:, :, syn.CPI, ch] = v[:, None]
    x[:, :, :, 1] = 1.0

    cand_t = x[:, -1, 1:, 0].copy()
    a, a_s = amplitudes
    planted, oracle = nonlin_planted_and_oracle(cand_t, kind, a=a, a_s=a_s)
    y = 0.7 * s[:, -1] + 0.5 * sin1 + 0.3 * cos1 + planted + np.sqrt(syn.NOISE_VAR) * rng.standard_normal(n)
    feats = _head_columns(s, sin1, cos1, sin2, cos2)
    return torch.tensor(x, dtype=torch.float32), feats, y, oracle, planted, cand_t


def make_nonlin_fold(
    seed: int,
    kind: str,
    *,
    amplitudes: tuple[float, float] = NONLIN_AMPLITUDES,
    n_train: int = syn.B,
    n_test: int = syn.N_TEST,
) -> GraphFold:
    """Non-linear screened-like fold with three hinge terms and one pairwise product (Section 3)."""
    if kind not in ("noise", "moderate", "strong"):
        raise ValueError(f"unknown nonlin kind {kind!r}")
    rng_train = np.random.default_rng(stream_seed("nonlin:train", seed))
    rng_test = np.random.default_rng(stream_seed("nonlin:test", seed))
    x_tr, f_tr, y_tr, o_tr, _, cand_tr = _draw_nonlin_split(rng_train, n_train, kind, amplitudes)
    x_te, f_te, y_te, o_te, planted_te, _ = _draw_nonlin_split(rng_test, n_test, kind, amplitudes)

    stats = compute_screen_stats(f_tr, y_tr, cand_tr)
    screen = _tiers_from_stats(stats)
    true_sources = {src for src, _ in true_edge_pairs("nonlin", kind)}
    true_mask = np.array([1.0 if (i + 1) in true_sources else 0.0 for i in range(syn.N - 1)], dtype=np.float64)
    edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign = build_screened_edges(
        screen, true_mask
    )
    return _build_fold(_FoldInputs(
        x_train=x_tr,
        x_test=x_te,
        f_train=f_tr,
        f_test=f_te,
        y_train=y_tr,
        y_test=y_te,
        oracle_train=o_tr,
        oracle_test=o_te,
        planted_test=planted_te,
        edge_index=edge_index,
        edge_tier=edge_tier,
        edge_is_true=edge_is_true,
        edge_is_fallback=edge_is_fallback,
        edge_q=edge_q,
        edge_sign=edge_sign,
        kind=kind,
        generator="nonlin",
        screen_stats=stats,
    ))


def _median_ols_oracle_gain(folds: Sequence[GraphFold]) -> float:
    return float(np.median([ols_start_mse(f) - oracle_mse(f) for f in folds]))


def calibrate_nonlin_amplitudes(
    seeds: Sequence[int] = DEV_SEEDS,
    *,
    grid: Sequence[float] = NONLIN_AMP_GRID,
    n_train: int = syn.B,
    n_test: int = syn.N_TEST,
) -> NonlinCalibration:
    """Select smallest grid ``(a, a_s)`` matching ``screened`` OLS-vs-oracle gains (zero fits)."""
    seed_tuple = tuple(int(s) for s in seeds)
    grid_tuple = tuple(float(v) for v in grid)
    if not seed_tuple or not grid_tuple:
        raise ValueError("seeds and grid must be non-empty")
    scr_mod_gain = _median_ols_oracle_gain(
        [make_screened_fold(s, "moderate", n_train=n_train, n_test=n_test) for s in seed_tuple]
    )
    scr_str_gain = _median_ols_oracle_gain(
        [make_screened_fold(s, "strong", n_train=n_train, n_test=n_test) for s in seed_tuple]
    )
    target_diff = scr_str_gain - scr_mod_gain

    chosen_a: float | None = None
    nl_mod_gain: float | None = None
    for cand_a in grid_tuple:
        gain = _median_ols_oracle_gain(
            [make_nonlin_fold(s, "moderate", amplitudes=(cand_a, 0.0), n_train=n_train, n_test=n_test) for s in seed_tuple]
        )
        if gain >= scr_mod_gain:
            chosen_a = cand_a
            nl_mod_gain = gain
            break

    chosen_as: float | None = None
    nl_str_gain: float | None = None
    if chosen_a is not None and nl_mod_gain is not None:
        for cand_as in grid_tuple:
            gain = _median_ols_oracle_gain(
                [
                    make_nonlin_fold(s, "strong", amplitudes=(chosen_a, cand_as), n_train=n_train, n_test=n_test)
                    for s in seed_tuple
                ]
            )
            if gain - nl_mod_gain >= target_diff:
                chosen_as = cand_as
                nl_str_gain = gain
                break

    return NonlinCalibration(
        a=chosen_a,
        a_s=chosen_as,
        qualified=(chosen_a is not None and chosen_as is not None),
        screened_moderate_gain=scr_mod_gain,
        screened_strong_gain=scr_str_gain,
        nonlin_moderate_gain=nl_mod_gain,
        nonlin_strong_gain=nl_str_gain,
        seeds=seed_tuple,
    )


def run_nonlin_screen_record(
    seeds: Sequence[int] = SCREEN_CHECK_SEEDS,
    *,
    a: float = NONLIN_AMPLITUDES[0],
    a_s: float = NONLIN_AMPLITUDES[1],
) -> dict[str, Any]:
    """Pre-fit per-parent discovery rates (core and any tier <= .20) for ``nonlin`` (no band gate)."""
    seed_tuple = tuple(int(s) for s in seeds)
    n_seeds = len(seed_tuple)
    if n_seeds == 0:
        raise ValueError("seeds must be non-empty")
    regimes: dict[str, Any] = {}
    for regime in ("noise", "moderate", "strong"):
        parents = tuple(src for src, _ in true_edge_pairs("nonlin", regime))
        core_hits = dict.fromkeys(parents, 0)
        any_hits = dict.fromkeys(parents, 0)
        any_q05 = 0
        any_q20 = 0
        n_fallback = 0
        for s in seed_tuple:
            fold = make_nonlin_fold(s, regime, amplitudes=(a, a_s), n_test=1)
            if fold.edge_q is None:
                raise ValueError(f"nonlin fold for seed {s} ({regime}) is missing edge_q")
            q_np = fold.edge_q.numpy()
            src_np = fold.edge_index[0].numpy()
            m05 = q_np <= 0.05
            m20 = q_np <= 0.20
            any_q05 += int(bool(m05.any()))
            any_q20 += int(bool(m20.any()))
            n_fallback += int(bool(fold.edge_is_fallback.any()))
            core_set = {int(src) for src in src_np[m05]}
            any_set = {int(src) for src in src_np[m20]}
            for p in parents:
                core_hits[p] += int(p in core_set)
                any_hits[p] += int(p in any_set)
        regimes[regime] = {
            "p_any_q05": any_q05 / n_seeds,
            "p_any_q20": any_q20 / n_seeds,
            "fallback_share": n_fallback / n_seeds,
            "parents": {
                p: {"core_rate": core_hits[p] / n_seeds, "any_tier_rate": any_hits[p] / n_seeds}
                for p in parents
            },
        }
    return {"seeds": seed_tuple, "n_seeds": n_seeds, "a": a, "a_s": a_s, "regimes": regimes}

