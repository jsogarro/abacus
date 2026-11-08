"""Window datasets — Task 4.1.1.

One sample is one forecast origin: the lookback window that ends AT the
origin, and the label for that origin. The window is cut by position and
never reaches past the origin, so a sample cannot contain a month the
forecaster could not have seen; that is structural, not a convention.

Each sample names its own panel, so every origin, training or test, can
bring the panel built from the history as known at that origin (PR-3.3,
PR-19.12, D-044). The window slice guarantees no later MONTH is read.
Passing each origin its own panel keeps a later VINTAGE out of the raw
values and gives a training window the same ragged publication-lag edge a
test window has. That choice is the caller's: this class cannot see vintage
dates.

Two things still reach a sample from after its origin, and both are
deliberate. The scaler is fitted once per fold, so a training window is
standardised with statistics from the fold's whole training span; that stops
at the fold's first test origin. And a series DU-001 proxies from its oldest
vintage carries that vintage's publication date, which can be years after
the origin and after the test origins too (PAYNSA's reference month 1999-12,
used at the 2000-01 origin, was published in 2008). The reference months
stay at or before the origin; the publication dates do not. PR-19.12 exempts
exactly those proxied values, logs them ``vintage_proxy=True`` and checks
every other feature as before (Amendment 3 item 2).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .tensors import OBSERVED, PanelTensor

__all__ = ("Sample", "WindowDataset")


class Sample(NamedTuple):
    """One origin. The default collate stacks these into a batched ``Sample``."""

    x: Tensor             # [lookback, nodes, features]; batched [B, T, N, F]
    node_present: Tensor  # [nodes] bool: node has an observed month in the window
    y: Tensor             # [] or [targets] label, 0.0 where y_mask is False
    y_mask: Tensor        # same shape as y, bool: that label exists
    origin: Tensor        # [] int64 position of the origin on the month grid


class WindowDataset(Dataset[Sample]):
    """Lookback windows over ``(panel, origin position)`` pairs.

    ``targets`` is aligned to the same month grid as every panel, with months
    on axis 0. It is either ``[months]``, one label per origin, or
    ``[months, targets]``, one label per origin and target: the forecast-all
    arm (A-11, PR-12.2) supervises every node, and each node's label can be
    missing on its own. ``targets[t]`` is the label, or labels, of origin
    ``t``; NaN means there is none, and any non-finite label is masked. The
    order of the target axis is the caller's and is not recorded here. The
    dataset keeps its own copy of ``targets``.
    Every panel must carry the same nodes in the same order, because a batch
    keeps node positions and drops node names.
    Months before the start of the grid are left-padded with zeros and
    ``observed = 0``, so an early origin still yields a full-length window.
    A node with no observed month in the window is absent: all of its
    features are zero and ``node_present`` is False.
    """

    def __init__(
        self,
        items: Sequence[tuple[PanelTensor, int]],
        targets: Tensor,
        lookback: int,
    ) -> None:
        if type(lookback) is not int or lookback < 1:
            raise ValueError("lookback must be a positive integer")
        if targets.dim() not in (1, 2) or 0 in targets.shape:
            raise ValueError("targets must be [months] or [months, targets], and nonempty")
        if not items:
            raise ValueError("items must be nonempty")
        grid = items[0][0].months
        nodes = items[0][0].node_ids
        for panel, origin in items:
            if len(panel.months) != targets.shape[0] or not panel.months.equals(grid):
                raise ValueError("every panel must share one month grid with the targets")
            if panel.node_ids != nodes:
                raise ValueError("every panel must carry the same nodes in the same order")
            if type(origin) is not int or not 0 <= origin < targets.shape[0]:
                raise ValueError(f"origin {origin!r} is outside the month grid")
        self._items = tuple(items)
        self._targets = targets.detach().to(torch.float32, copy=True)
        self._lookback = lookback

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> Sample:
        panel, origin = self._items[index]
        start = origin - self._lookback + 1
        window = panel.features[max(start, 0): origin + 1]
        if start < 0:
            pad = window.new_zeros((-start, *window.shape[1:]))
            window = torch.cat([pad, window], dim=0)
        present = window[:, :, OBSERVED].bool().any(dim=0)
        window = window * present[None, :, None]
        label = self._targets[origin]
        has_label = torch.isfinite(label)
        return Sample(
            x=window,
            node_present=present,
            y=torch.where(has_label, label, torch.zeros_like(label)),
            y_mask=has_label,
            origin=torch.tensor(origin, dtype=torch.int64),
        )
