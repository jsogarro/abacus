"""Window datasets — Task 4.1.1.

One sample is one forecast origin: the lookback window that ends AT the
origin, and the label for that origin. The window is cut by position and
never reaches past the origin, so a sample cannot contain a month the
forecaster could not have seen; that is structural, not a convention.

Each sample names its own panel. Training origins in a fold share the panel
built from the fold's as-of history; every test origin brings the panel
built from its own vintage (PR-3.3), so a later vintage never reaches an
earlier origin.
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
    y: Tensor             # [] label, 0.0 where y_mask is False
    y_mask: Tensor        # [] bool: the label exists
    origin: Tensor        # [] int64 position of the origin on the month grid


class WindowDataset(Dataset[Sample]):
    """Lookback windows over ``(panel, origin position)`` pairs.

    ``targets`` is aligned to the same month grid as every panel:
    ``targets[t]`` is the label of origin ``t``, NaN where there is none.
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
        if targets.dim() != 1:
            raise ValueError("targets must be one-dimensional")
        if not items:
            raise ValueError("items must be nonempty")
        grid = items[0][0].months
        for panel, origin in items:
            if len(panel.months) != targets.shape[0] or not panel.months.equals(grid):
                raise ValueError("every panel must share one month grid with the targets")
            if type(origin) is not int or not 0 <= origin < targets.shape[0]:
                raise ValueError(f"origin {origin!r} is outside the month grid")
        self._items = tuple(items)
        self._targets = targets.to(torch.float32)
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
        has_label = ~torch.isnan(label)
        return Sample(
            x=window,
            node_present=present,
            y=torch.where(has_label, label, torch.zeros_like(label)),
            y_mask=has_label,
            origin=torch.tensor(origin, dtype=torch.int64),
        )
