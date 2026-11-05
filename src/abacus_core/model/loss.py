"""Task 4.3.1: masked multi-output loss, L = (L_CPI + λ·(1/N)·Σ L_j/s_j²) / s_CPI² (A-11, PR-12.2/12.3, D-062).

Target 0 is CPI; every other target is an auxiliary candidate node. The bracket is
PR-12.2's registered objective, so λ is the preregistered λ; dividing by s_CPI² only
puts the loss in standardised units and does not move its minimiser. N is passed
explicitly and fixed. A masked label or prediction contributes exactly
zero gradient, even when it holds NaN or inf (PR-19.4). λ = 0 is the CPI-only arm
and λ > 0 the forecast-all arm (PR-12.1): one loss, a mask-bit flip.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor


_TINY = torch.finfo(torch.float32).tiny


class TargetScale(NamedTuple):
    mean: Tensor     # [K] training-window mean per target; 0 where there is no label
    scale: Tensor    # [K] training-window population SD per target; 1 where undefined or zero


def check_target_scale(scale: TargetScale, targets: int) -> None:
    """One finite mean and one finite positive scale per target."""
    if scale.mean.shape != (targets,) or scale.scale.shape != (targets,):
        raise ValueError("scale must have one entry per target")
    if not bool(torch.isfinite(scale.mean).all()) or not bool((torch.isfinite(scale.scale) & (scale.scale > 0)).all()):
        raise ValueError("scale needs finite means and finite positive scales")


def fit_target_scale(targets: Tensor, fit_rows: Sequence[int], mask: Tensor | None = None) -> TargetScale:
    """Per-target mean and SD on ``fit_rows`` (and ``mask``) only.

    A target with no label gets (0, 1). A target whose labels do not spread keeps its
    observed mean with scale 1, so its error is still measured from its own level.
    """
    if targets.dim() not in (1, 2):
        raise ValueError("targets must be [months] or [months, K]")
    table = targets.to(torch.float64).reshape(targets.shape[0], -1)
    rows = tuple(fit_rows)
    if not rows or len(set(rows)) != len(rows) or any(type(r) is not int for r in rows):
        raise ValueError("fit_rows must be nonempty, unique, exact integers")
    if min(rows) < 0 or max(rows) >= table.shape[0]:
        raise ValueError("fit_rows are outside the targets")
    keep = torch.isfinite(table)
    if mask is not None:
        if mask.dtype != torch.bool or mask.reshape(mask.shape[0], -1).shape != table.shape:
            raise ValueError("mask must be a bool tensor shaped like targets")
        keep = keep & mask.reshape(table.shape)
    means: list[float] = []
    scales: list[float] = []
    for column, valid in zip(table[list(rows)].T, keep[list(rows)].T):
        seen = column[valid]
        spread = float(seen.std(unbiased=False)) if seen.numel() else 0.0
        means.append(float(seen.mean()) if seen.numel() else 0.0)
        scales.append(spread if spread >= _TINY else 1.0)    # a spread float32 cannot hold counts as none
    return TargetScale(torch.tensor(means, dtype=torch.float32), torch.tensor(scales, dtype=torch.float32))


def label_mask(y_mask: Tensor, node_present: Tensor, target_nodes: Sequence[int]) -> Tensor:
    """D-052: a label counts only if it exists and its node is present at the origin."""
    nodes = list(target_nodes)
    if y_mask.dim() != 2 or node_present.dim() != 2 or y_mask.shape[1] != len(nodes) \
            or node_present.shape[0] != y_mask.shape[0]:
        raise ValueError("y_mask must be [B, K] and node_present [B, N] with K = len(target_nodes)")
    if y_mask.dtype != torch.bool or node_present.dtype != torch.bool:
        raise ValueError("y_mask and node_present must be bool tensors")
    if any(type(n) is not int or not 0 <= n < node_present.shape[1] for n in nodes):
        raise ValueError("target_nodes must be integers inside the panel")
    return y_mask & node_present[:, nodes]


def masked_mse(pred: Tensor, y: Tensor, mask: Tensor) -> Tensor:
    """Per-target mean squared error over valid rows, ``[K]``; a target with none gives 0."""
    if pred.shape != y.shape or pred.shape != mask.shape or pred.dim() != 2:
        raise ValueError("pred, y and mask must share shape [B, K]")
    if mask.dtype != torch.bool:
        raise ValueError("mask must be a bool tensor")
    # Square outside the where: the unselected branch then receives an exact zero
    # gradient through a subtraction, never 0 * NaN through a square (PR-19.4).
    error = torch.where(mask, pred - y, torch.zeros_like(pred))
    return (error**2).sum(0) / mask.sum(0).clamp_min(1)


def supervised_loss(
    pred: Tensor, y: Tensor, mask: Tensor, scale: TargetScale, *, lam: float, n_aux: int
) -> Tensor:
    """L = (L_CPI + λ·(1/N)·Σ_j L_j/s_j²) / s_CPI², N = n_aux = K − 1 (A-11, PR-12.2/12.3, D-062)."""
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and non-negative")
    per_target = masked_mse(pred, y, mask)
    check_target_scale(scale, per_target.shape[0])
    if n_aux != per_target.shape[0] - 1:
        raise ValueError("n_aux must equal the number of auxiliary targets (K − 1)")
    # The CPI term is always reduced over its own column: a float32 sum over a wider matrix can round
    # differently, and the paired arms must agree bit for bit (D-045, A-11).
    cpi = masked_mse(pred[:, :1], y[:, :1], mask[:, :1])[0]
    if lam == 0 or n_aux == 0:
        # Keep the auxiliary columns out of the graph entirely: their gradient is then an exact +0,
        # bit-identical to the forecast-all loss with every auxiliary mask off.
        return cpi / scale.scale[0] ** 2
    auxiliary = (per_target[1:] / scale.scale[1:] ** 2).sum() / n_aux
    return (cpi + lam * auxiliary) / scale.scale[0] ** 2
