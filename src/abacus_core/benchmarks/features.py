"""Full-pool lagged feature table for Task 5.2.1.

PR-14.3 / A-13 fix the XGBoost benchmark's feature set to "the full 30-node
lagged candidate pool": every node's own history, not the subset that
survives any arm's Granger screen. The previously specified information-matched
configuration (XGBoost restricted to Arm 1's surviving neighbours) is rejected
by name in the pre-registration, because it would hand the benchmark a feature
set already filtered by a screen the design itself calls underpowered at
N = 30, h = 6. This module exists so that filtering can never happen by
accident: it takes a node list and returns lagged columns for every one of
them, with no notion of which edges a Granger test found.

MISSING LAGS ARE NEVER FILLED
    A lag that reaches before the start of ``history`` is NaN. XGBoost's own
    missing-value handling (every ``DMatrix`` defaults to ``missing=nan``)
    reads that as "no information from this lag", which is what it is; this
    module does not impute, forward-fill or zero it, the same no-invention
    rule ``abacus_core.model.tensors`` applies to unobserved months.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
import pandas as pd

__all__ = ("DEFAULT_LAGS", "fourier2", "build_pool_feature_table")

#: Own lags per node. Matches Task 3.1.2's GRANGER_P so the two arms read a
#: comparably deep history; PR-14.3 does not fix a lag count, so this is a
#: project default, not a locked rule, and callers may pass another value.
DEFAULT_LAGS = 6


def fourier2(periods: pd.PeriodIndex) -> NDArray[np.float64]:
    """Fourier-2 calendar terms, ``[time, 4]``: sin and cos at harmonics 1 and 2 of month/12.

    Same formula Task 3.1.2's Granger control and ``abacus_core.model.tensors``
    use, so a seasonal signal is encoded identically everywhere it appears.
    """
    month = np.asarray(periods.month, dtype=np.float64)
    columns: list[NDArray[np.float64]] = []
    for harmonic in (1, 2):
        angle = 2.0 * np.pi * harmonic * month / 12.0
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))
    return np.column_stack(columns)


def build_pool_feature_table(
    history: pd.DataFrame,
    node_ids: Sequence[str],
    lags: int = DEFAULT_LAGS,
) -> pd.DataFrame:
    """One row per month in ``history``, one column per ``(node, lag)`` plus 4 calendar columns.

    ``history`` holds one Arm 1-transformed value per node, one column per
    node, on a continuous monthly ``PeriodIndex`` — the same panel
    ``apply_arm1``/``represent_levels`` already build upstream in the
    notebook. Every node in ``node_ids`` contributes ``lags`` columns
    (its own value at lag 0 through ``lags - 1``); there is no cause/effect
    distinction and no overlap exclusion, because this is one flat feature
    table for one model, not a family of pairwise tests.
    """
    nodes = tuple(node_ids)
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("node_ids must be nonempty and unique")
    missing = [node for node in nodes if node not in history.columns]
    if missing:
        raise ValueError(f"history has no column for nodes {missing}")
    if not isinstance(history.index, pd.PeriodIndex) or history.index.freqstr not in {"M", "ME"}:
        raise ValueError("history index must be a monthly PeriodIndex")
    if len(history.index) and not history.index.equals(
        pd.period_range(history.index[0], history.index[-1], freq="M")
    ):
        raise ValueError("history index must be continuous and increasing")
    if type(lags) is not int or lags < 1:
        raise ValueError("lags must be a positive integer")

    columns: dict[str, pd.Series[float]] = {}
    for node in nodes:
        series = history[node]
        for lag in range(lags):
            columns[f"{node}__lag{lag}"] = series.shift(lag)
    calendar = fourier2(history.index)
    for name, values in zip(("sin_1", "cos_1", "sin_2", "cos_2"), calendar.T):
        columns[name] = pd.Series(values, index=history.index)
    return pd.DataFrame(columns, index=history.index)
