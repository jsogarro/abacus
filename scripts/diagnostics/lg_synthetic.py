"""Synthetic fold generators, edge tiering and screen checks for the light-graph study (T5, T6).

No file under ``data/`` or ``verification/`` is read: every fold is drawn from deterministic
SHA-256-derived RNG streams. Train and test splits always draw from independent streams so
held-out rows cannot affect training inputs, screening or fitted state.
"""
from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_synthetic as syn  # noqa: E402

PARITY_SEEDS: tuple[int, ...] = tuple(range(0, 5))
DEV_SEEDS: tuple[int, ...] = (5, 6)
CONFIRM_SEEDS: tuple[int, ...] = tuple(range(11, 21))
REPLICATION_SEEDS: tuple[int, ...] = tuple(range(21, 31))
SCREEN_CHECK_SEEDS: tuple[int, ...] = tuple(range(1000, 1200))

TIER_CORE = 0
TIER_CANDIDATE = 1
VALID_TIERS = frozenset({"single", "core", "merged10", "merged20", "two"})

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


def _build_fold(
    *,
    x_train: Tensor,
    x_test: Tensor,
    f_train: np.ndarray,
    f_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    oracle_train: np.ndarray,
    oracle_test: np.ndarray,
    planted_test: np.ndarray,
    edge_index: Tensor,
    edge_tier: Tensor,
    edge_is_true: Tensor,
    edge_is_fallback: Tensor,
    edge_q: Tensor | None,
    edge_sign: Tensor | None,
    kind: str,
    generator: str,
) -> GraphFold:
    y_test_f64 = np.ascontiguousarray(y_test, dtype=np.float64)
    y_sha = _y_test_digest(y_test_f64)
    h = hashlib.sha256()
    h.update(f"generator={generator};kind={kind};".encode())
    for name, val in (
        ("x_train", x_train),
        ("x_test", x_test),
        ("f_train", f_train),
        ("f_test", f_test),
        ("y_train", y_train),
        ("y_test", y_test_f64),
        ("oracle_train", oracle_train),
        ("oracle_test", oracle_test),
        ("planted_test", planted_test),
        ("edge_index", edge_index),
        ("edge_tier", edge_tier),
        ("edge_is_true", edge_is_true),
        ("edge_is_fallback", edge_is_fallback),
        ("edge_q", edge_q),
        ("edge_sign", edge_sign),
    ):
        _array_or_tensor_bytes(h, name, val)
    return GraphFold(
        x_train=x_train,
        x_test=x_test,
        f_train=f_train,
        f_test=f_test,
        y_train=y_train,
        y_test=y_test_f64,
        oracle_train=oracle_train,
        oracle_test=oracle_test,
        planted_test=planted_test,
        edge_index=edge_index,
        edge_tier=edge_tier,
        edge_is_true=edge_is_true,
        edge_is_fallback=edge_is_fallback,
        edge_q=edge_q,
        edge_sign=edge_sign,
        kind=kind,
        generator=generator,
        fold_sha256=h.hexdigest(),
        y_test_sha256=y_sha,
    )


def oracle_predict(fold: GraphFold) -> np.ndarray:
    """Train-only OLS on ``[1, f_train, oracle_train]`` evaluated on the test rows."""
    a = np.column_stack([np.ones(len(fold.y_train)), fold.f_train, fold.oracle_train])
    coef = np.linalg.lstsq(a, fold.y_train, rcond=None)[0]
    b = np.column_stack([np.ones(len(fold.y_test)), fold.f_test, fold.oracle_test])
    return b @ coef


def oracle_mse(fold: GraphFold) -> float:
    return syn._mse(oracle_predict(fold), fold.y_test)


def from_d066(fold: syn.Fold) -> GraphFold:
    """Wrap an unchanged ``d066_synthetic.Fold`` as a ``known1hop`` ``GraphFold``."""
    if fold.kind not in _D066_KIND_TO_REGIME:
        raise ValueError(f"unknown d066 fold kind {fold.kind!r}")
    regime = _D066_KIND_TO_REGIME[fold.kind]
    return _build_fold(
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
    )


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
    return _build_fold(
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
    )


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
