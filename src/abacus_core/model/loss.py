"""Task 4.3.1: masked multi-output loss, L = L_CPI/s² + λ·(1/N)·Σ L_j/s_j² (A-11, PR-12.2/12.3, D-055).

Target 0 is CPI; every other target is an auxiliary candidate node. All terms are
scored in training-window standardised units so λ means the same in every fold.
N is passed explicitly and fixed. A masked label or prediction contributes exactly
zero gradient, even when it holds NaN or inf (PR-19.4). λ = 0 is the CPI-only arm
and λ > 0 the forecast-all arm (PR-12.1): one loss, a mask-bit flip.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor


class TargetScale(NamedTuple):
    mean: Tensor     # [K] training-window mean per target
    scale: Tensor    # [K] training-window population SD per target; 1 where undefined or zero


def fit_target_scale(targets: Tensor, fit_rows: Sequence[int], mask: Tensor | None = None) -> TargetScale:
    """Per-target mean and SD on ``fit_rows`` (and ``mask``) only; D-037's rule: none or zero spread gives (0, 1)."""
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
        usable = seen.numel() > 0 and spread > 0.0
        means.append(float(seen.mean()) if usable else 0.0)
        scales.append(spread if usable else 1.0)
    return TargetScale(torch.tensor(means, dtype=torch.float32), torch.tensor(scales, dtype=torch.float32))
