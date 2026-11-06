"""Panel tensors — Task 4.1.2.

Turns one as-of history (months x nodes, already transformed) into the feature
tensor the encoder reads: ``[time, nodes, features]``. A batch of lookback
windows cut from it is the 4D tensor ``[batch, time, nodes, features]``.

FEATURES, in order
    value      standardised transformed value; 0.0 where the month is unobserved
    observed   1.0 where the month is observed as of this history, else 0.0
    sin_1 cos_1 sin_2 cos_2
               Fourier-2 calendar terms (PR-6.3), zero for non-seasonal nodes

MISSING VALUES ARE NEVER FILLED FROM DATA
    An unobserved month carries value 0.0 and observed 0.0. Zero is the
    training mean after standardisation, so it adds no information; the flag
    tells the encoder which zeros are real. Nothing is carried forward,
    interpolated or read from a later vintage, apart from the values PR-4.3
    proxies from their oldest vintage, which PR-19.12 exempts by name and
    logs ``vintage_proxy=True``.

SCALING IS FITTED ON EXPLICIT ROWS ONLY
    ``fit_node_scaler`` takes the row positions it may read and nothing else,
    the same contract as ``abacus_core.scaling``. That module is not reused
    here because it standardises a channel across all nodes and rejects
    missing values; this needs one mean and scale per node over a ragged panel.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor

__all__ = (
    "FEATURE_NAMES",
    "VALUE",
    "OBSERVED",
    "NodeScaler",
    "PanelTensor",
    "fourier2",
    "fit_node_scaler",
    "build_panel_tensor",
)

FEATURE_NAMES: tuple[str, ...] = ("value", "observed", "sin_1", "cos_1", "sin_2", "cos_2")
VALUE = 0
OBSERVED = 1
_FOURIER_HARMONICS = 2


class PanelError(ValueError):
    """Raised when a panel cannot be turned into a valid tensor."""


def fourier2(months: pd.PeriodIndex) -> NDArray[np.float64]:
    """Fourier-2 calendar terms, ``[time, 4]``: sin and cos at 12 and 6 months."""
    month = np.asarray(months.month, dtype=np.float64)
    columns: list[NDArray[np.float64]] = []
    for harmonic in range(1, _FOURIER_HARMONICS + 1):
        angle = 2.0 * np.pi * harmonic * month / 12.0
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))
    return np.column_stack(columns)


def _monthly_index(frame: pd.DataFrame) -> pd.PeriodIndex:
    index = frame.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr != "M":
        raise PanelError("frame index must be a monthly PeriodIndex")
    if len(index) == 0:
        raise PanelError("frame has no months")
    if not index.equals(pd.period_range(index[0], index[-1], freq="M")):
        raise PanelError("frame index must be continuous and increasing")
    return index


def _node_values(frame: pd.DataFrame, node_ids: Sequence[str]) -> NDArray[np.float64]:
    nodes = tuple(node_ids)
    if not nodes or len(set(nodes)) != len(nodes):
        raise PanelError("node_ids must be nonempty and unique")
    missing = [node for node in nodes if node not in frame.columns]
    if missing:
        raise PanelError(f"frame has no column for nodes {missing}")
    values = frame.loc[:, list(nodes)].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise PanelError("frame contains infinite values")
    return values


@dataclass(frozen=True)
class NodeScaler:
    """One mean and one scale per node, fitted on explicit rows."""

    node_ids: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]


def fit_node_scaler(
    frame: pd.DataFrame, node_ids: Sequence[str], fit_positions: Sequence[int]
) -> NodeScaler:
    """Fit per-node mean and standard deviation on ``fit_positions`` only.

    A node with no observed value in those rows, or with zero spread, gets
    mean 0 and scale 1, so it passes through unchanged rather than dividing
    by zero.
    """
    _monthly_index(frame)
    values = _node_values(frame, node_ids)
    positions = tuple(fit_positions)
    if any(type(position) is not int for position in positions):
        raise PanelError("fit_positions must be exact integers")
    if not positions or len(set(positions)) != len(positions):
        raise PanelError("fit_positions must be nonempty and unique")
    if min(positions) < 0 or max(positions) >= values.shape[0]:
        raise PanelError("fit_positions are outside the frame")
    rows = values[np.asarray(positions, dtype=np.intp)]
    means: list[float] = []
    scales: list[float] = []
    for column in rows.T:
        seen = column[~np.isnan(column)]
        spread = float(seen.std()) if seen.size else 0.0
        usable = seen.size > 0 and spread > 0.0
        means.append(float(seen.mean()) if usable else 0.0)
        scales.append(spread if usable else 1.0)
    return NodeScaler(tuple(node_ids), tuple(means), tuple(scales))


@dataclass(frozen=True)
class PanelTensor:
    """One as-of history as ``[time, nodes, features]``, float32."""

    features: Tensor
    months: pd.PeriodIndex
    node_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        expected = (len(self.months), len(self.node_ids), len(FEATURE_NAMES))
        if tuple(self.features.shape) != expected:
            raise PanelError(f"features has shape {tuple(self.features.shape)}, expected {expected}")
        if not bool(torch.isfinite(self.features).all()):
            raise PanelError("features must be finite")


def build_panel_tensor(
    frame: pd.DataFrame,
    node_ids: Sequence[str],
    seasonal_nodes: Collection[str],
    scaler: NodeScaler,
) -> PanelTensor:
    """Build the feature tensor for one as-of history.

    ``frame`` holds transformed values, one row per month and one column per
    node, NaN where a month is not observed as of this history. ``scaler``
    must have been fitted for the same nodes in the same order.
    """
    months = _monthly_index(frame)
    nodes = tuple(node_ids)
    values = _node_values(frame, nodes)
    if scaler.node_ids != nodes:
        raise PanelError("scaler was fitted for a different node order")
    unknown = sorted(set(seasonal_nodes) - set(nodes))
    if unknown:
        raise PanelError(f"seasonal_nodes names nodes outside node_ids: {unknown}")

    observed = ~np.isnan(values)
    scaled = (values - np.asarray(scaler.mean)) / np.asarray(scaler.scale)
    scaled = np.where(observed, scaled, 0.0)

    seasonal = np.asarray([node in seasonal_nodes for node in nodes], dtype=np.float64)
    calendar = fourier2(months)[:, None, :] * seasonal[None, :, None]

    stacked = np.concatenate(
        [scaled[:, :, None], observed.astype(np.float64)[:, :, None], calendar], axis=2
    )
    return PanelTensor(torch.from_numpy(stacked).to(torch.float32), months, nodes)
