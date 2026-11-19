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

``HISTORY`` MUST ALREADY BE ORIGIN-SAFE (D-044)
    ``build_pool_feature_table`` only shifts columns; it has no notion of
    when any value in ``history`` was published, so it cannot by itself
    guarantee D-044 (an origin only sees what was known as of that origin).
    Passing one shared snapshot's columns in for every row — built once
    "as of" a single later date and reused for earlier origins too — lets a
    revision known only by that snapshot's own as-of date leak backward into
    every earlier row. That single-snapshot failure mode is also why
    ``build_origin_safe_pool_feature_table`` below does not build a
    ``history`` for ``build_pool_feature_table`` to shift at all: no single
    column can be correct for two different origins that each need a
    different as-known-at cutoff for the *same* past month. It calls
    ``align_monthly_asof`` once per origin instead, so a value unavailable
    at its own period's end becomes usable once a *later* origin's own asof
    reaches its release date — the opposite failure mode a naive "freeze
    each month to its own release" fix would have. A ``history`` already
    known to reflect a single as-of date throughout (for example, scoring
    predictions for one fixed origin) may still be built by hand and shifted
    with ``build_pool_feature_table`` directly.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import re

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from ..alignment import AlignmentPolicy, align_monthly_asof
from ..temporal import DateLike

__all__ = (
    "DEFAULT_LAGS", "fourier2", "build_pool_feature_table", "build_origin_safe_pool_feature_table",
    "lag_coverage",
)

_LAG_COLUMN = re.compile(r"\A(?P<node>.+)__lag(?P<lag>[0-9]+)\Z")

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

    ``history`` holds one value per node, one column per node, on a
    continuous monthly ``PeriodIndex``. Every node in ``node_ids``
    contributes ``lags`` columns (its own value at lag 0 through
    ``lags - 1``); there is no cause/effect distinction and no overlap
    exclusion, because this is one flat feature table for one model, not a
    family of pairwise tests. This function only shifts columns it is
    given — see the module docstring's D-044 note on where ``history``
    itself must come from, and ``build_origin_safe_pool_feature_table``
    below for the origin-safe alternative when it must span more than one
    origin's worth of truth.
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


def build_origin_safe_pool_feature_table(
    events: pd.DataFrame,
    origins: Sequence[DateLike],
    node_ids: Sequence[str],
    policies: Mapping[str, AlignmentPolicy],
    lags: int = DEFAULT_LAGS,
) -> pd.DataFrame:
    """One row per origin, one column per ``(node, lag)`` plus 4 calendar columns.

    Unlike ``build_pool_feature_table``, there is no single shared
    ``history`` column to shift here, because no single column can be
    correct for two different origins that each need a different
    as-known-at cutoff for the *same* past month. Lag ``L`` at origin ``O``
    is month ``O - L`` as known **at O** (``align_monthly_asof(events, O,
    ...)``), not as known at month ``O - L``'s own end: a value unavailable
    at its own period's end becomes usable once a later origin's own asof
    reaches its release date, and a correction released after ``O`` still
    cannot appear at ``O``'s own row, for any lag.
    """
    nodes = tuple(node_ids)
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("node_ids must be nonempty and unique")
    missing = [node for node in nodes if node not in policies]
    if missing:
        raise ValueError(f"policies has no entry for nodes {missing}")
    if type(lags) is not int or lags < 1:
        raise ValueError("lags must be a positive integer")
    node_policies = {node: policies[node] for node in nodes}

    origin_grid = pd.DatetimeIndex([pd.Timestamp(value) for value in origins])
    if origin_grid.empty:
        raise ValueError("origins must be nonempty")
    if origin_grid.has_duplicates or not origin_grid.equals(origin_grid.sort_values()):
        raise ValueError("origins must be unique and increasing")

    rows: list[dict[str, float]] = []
    for origin in origin_grid:
        wanted_periods = [origin - pd.offsets.MonthEnd(lag) for lag in range(lags)]
        long_form = align_monthly_asof(events, origin, sorted(wanted_periods), node_policies)
        wide = long_form.pivot(index="origin", columns="series", values="value")
        rows.append({
            f"{node}__lag{lag}": (
                float(wide.loc[wanted_periods[lag], node])  # type: ignore[arg-type]
                if wanted_periods[lag] in wide.index and node in wide.columns
                else np.nan
            )
            for node in nodes
            for lag in range(lags)
        })

    period_index = pd.PeriodIndex(origin_grid, freq="M")
    table = pd.DataFrame(rows, index=period_index)
    calendar = fourier2(period_index)
    for name, values in zip(("sin_1", "cos_1", "sin_2", "cos_2"), calendar.T):
        table[name] = values
    return table


def lag_coverage(frame: pd.DataFrame, *, rows: Sequence[int]) -> pd.DataFrame:
    """Which lags of each node are finite on ``rows``, and which are never finite.

    ``rows`` are positions in ``frame``, the origins the caller wants reported.
    A lag is present when it is finite at least once there. A node with no
    present lag has ``live`` False. The table records the gap. It does not
    raise, and it does not fill a missing lag: the history is absent, and the
    model fits on the lags that exist. Columns that are not ``node__lagN``
    are ignored. The lag count is whatever columns ``frame`` has.
    """
    positions = [int(row) for row in rows]
    if any(row < 0 or row >= len(frame) for row in positions):
        raise ValueError("lag_coverage rows must be positions inside the frame")
    subset = frame.iloc[positions]
    by_node: dict[str, dict[int, bool]] = {}
    node_order: list[str] = []
    for column in frame.columns:
        match = _LAG_COLUMN.fullmatch(str(column))
        if match is None:
            continue
        node = match.group("node")
        lag = int(match.group("lag"))
        if node not in by_node:
            by_node[node] = {}
            node_order.append(node)
        values = subset[column].to_numpy(dtype=float)
        by_node[node][lag] = bool(values.size) and bool(np.isfinite(values).any())
    records = []
    for node in node_order:
        lags = by_node[node]
        present = [lag for lag in sorted(lags) if lags[lag]]
        absent = [lag for lag in sorted(lags) if not lags[lag]]
        records.append({
            "node": node,
            "n_present": len(present),
            "n_absent": len(absent),
            "present_lags": ";".join(str(lag) for lag in present),
            "absent_lags": ";".join(str(lag) for lag in absent),
            "live": bool(present),
        })
    columns = ["node", "n_present", "n_absent", "present_lags", "absent_lags", "live"]
    return pd.DataFrame(records, columns=columns)

