"""Task 6a.1.1 (spec D.1): the approved auxiliary labels and their fit masks.

What the label is
-----------------
For a non-CPI auxiliary node ``j`` the target is the horizon-average change in
the adopted **level representation**::

    y^(h)_(j,t) = (r^j_(t+h) - r^j_t) / h

where ``r`` is the representation D.1 names — log for the log-class series, raw
for the adopted rate/index classes, the registered arcsinh rule where it
applies.  It is *not* the stationary/FFD value at ``t + h``, and this module
never differences, transforms or levels a series: the caller hands in ``r`` and
gets the registered label back.

CPI is the exception.  It keeps its frozen target, the annualised cumulative
change ``(1200 / h) [ln P_(t+h) - ln P_t]``, which is the same expression with
``r = ln P`` and the 1200 factor.  So column 0 is the 1200-scaled CPI label and
columns 1..K are the auxiliary labels; the caller puts CPI at ``target_node``.

Why the masks are part of the result
------------------------------------
D.1 admits a label only when both endpoints are available under the publication
policy, and D.052 admits a row only when the node is present at the origin.
Three independent things can therefore remove a label, and the fit needs to
know which one did:

``endpoint_mask``
    ``t + h`` is on the month grid, ``r`` is finite at both endpoints, and the
    endpoint month is at or before ``label_bound``.  A label whose endpoint the
    validation boundary has not reached is dropped, not computed and hidden.
``presence_mask``
    the node has a level at the origin (D.052 node absence).
``publication_mask``
    both endpoints were published no later than the caller's information set,
    read from the supplied ``endpoint_known_at`` dates.  A missing date fails
    closed: NaT is never "published".

The DU-001 oldest-vintage proxy is the one allowed exception.  A node listed in
``proxy_nodes`` carries a ``proxy_mask`` tag and is admitted by that tag rather
than by an ordinary publication claim — D.1 is explicit that a proxy's old
reference month does not make it ordinarily eligible.

Purity
------
Levels, horizon and node names in; labels and masks out.  No I/O, no fitting,
no scaler, no fold.  The training-label as-of vintage is the caller's choice
(``label_known_by``), so this module cannot silently reach a later vintage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor

from ..timing import VALIDATION_LABEL_BOUND
from .ar_skip import ANNUALISATION, AR_HORIZONS

__all__ = (
    "ANNUALISED_TARGET_SCALE",
    "AuxiliaryLabelError",
    "AuxiliaryLabels",
    "build_auxiliary_labels",
)

#: D.1 keeps CPI on its frozen annualised target: 1200 x the h-month log change / h.
ANNUALISED_TARGET_SCALE: Final = ANNUALISATION

type DateLike = date | datetime | pd.Timestamp | pd.Period | str


class AuxiliaryLabelError(ValueError):
    """Raised when the level table or a requested node cannot produce a label."""


@dataclass(frozen=True, slots=True, eq=False)
class AuxiliaryLabels:
    """The approved label table and the four masks that decide which cells it holds.

    ``labels`` is already the admissible table: a cell that any mask removes is
    NaN, so a caller that forgets the mask still cannot read a dropped label.
    The masks are kept because D.1 asks for the reason and the audit trail, and
    because the per-target scale is fitted on ``fit_mask`` rows only.
    """

    horizon: int
    target_node: str
    auxiliary_nodes: tuple[str, ...]
    labels: Tensor              # [months, 1 + K] float32; NaN where fit_mask is False
    endpoint_mask: Tensor       # [months, 1 + K] bool
    publication_mask: Tensor    # [months, 1 + K] bool
    presence_mask: Tensor       # [months, 1 + K] bool
    proxy_mask: Tensor          # [months, 1 + K] bool

    def __post_init__(self) -> None:
        columns = 1 + len(self.auxiliary_nodes)
        if not self.auxiliary_nodes:
            raise AuxiliaryLabelError("at least one auxiliary node is required")
        if len(set(self.auxiliary_nodes)) != len(self.auxiliary_nodes):
            raise AuxiliaryLabelError("auxiliary nodes must be unique")
        if self.target_node in self.auxiliary_nodes:
            raise AuxiliaryLabelError("the target node cannot also be an auxiliary node")
        if self.labels.dim() != 2 or self.labels.shape[1] != columns:
            raise AuxiliaryLabelError(f"labels must be [months, {columns}]")
        for name in ("endpoint_mask", "publication_mask", "presence_mask", "proxy_mask"):
            mask = getattr(self, name)
            if mask.dtype != torch.bool or mask.shape != self.labels.shape:
                raise AuxiliaryLabelError(f"{name} must be a bool tensor shaped like labels")
        if bool(torch.isnan(self.labels[self.fit_mask]).any()):
            raise AuxiliaryLabelError("an admitted label is NaN")

    @property
    def node_ids(self) -> tuple[str, ...]:
        """Column order: the CPI target first, then the auxiliary nodes."""
        return (self.target_node, *self.auxiliary_nodes)

    @property
    def fit_mask(self) -> Tensor:
        """D.1 + D.052: endpoint available, node present, and published or proxy-tagged."""
        return self.endpoint_mask & self.presence_mask & (self.publication_mask | self.proxy_mask)

    @property
    def columns(self) -> int:
        """Number of targets, ``K``; ``n_aux = K - 1`` stays fixed even when a node is masked."""
        return 1 + len(self.auxiliary_nodes)


def _check_horizon(horizon: object) -> int:
    if type(horizon) is not int or horizon not in AR_HORIZONS:
        raise AuxiliaryLabelError(f"horizon {horizon!r} is not one of {AR_HORIZONS}")
    return horizon


def _monthly_index(frame: pd.DataFrame, label: str) -> pd.PeriodIndex:
    index = frame.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr != "M":
        raise AuxiliaryLabelError(f"{label} must be indexed by a monthly PeriodIndex")
    if len(index) == 0:
        raise AuxiliaryLabelError(f"{label} has no months")
    if not index.equals(pd.period_range(index[0], index[-1], freq="M")):
        raise AuxiliaryLabelError(f"{label} index must be continuous and increasing")
    return index


def _matrix(frame: pd.DataFrame, nodes: Sequence[str], label: str) -> NDArray[np.float64]:
    missing = [node for node in nodes if node not in frame.columns]
    if missing:
        raise AuxiliaryLabelError(f"{label} has no column for nodes {missing}")
    values = frame.loc[:, list(nodes)].to_numpy(dtype=np.float64)
    if bool(np.isinf(values).any()):
        raise AuxiliaryLabelError(f"{label} carries an infinite value")
    return values


def _known_matrix(
    frame: pd.DataFrame, nodes: Sequence[str], months: pd.PeriodIndex
) -> NDArray[np.datetime64]:
    if not isinstance(frame.index, pd.PeriodIndex) or not frame.index.equals(months):
        raise AuxiliaryLabelError("endpoint_known_at must share the levels month grid")
    missing = [node for node in nodes if node not in frame.columns]
    if missing:
        raise AuxiliaryLabelError(f"endpoint_known_at has no column for nodes {missing}")
    return frame.loc[:, list(nodes)].to_numpy(dtype="datetime64[ns]")


def _bound_period(value: DateLike) -> pd.Period:
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise AuxiliaryLabelError("label_bound must be a month-representable date") from error
    if pd.isna(stamp):
        raise AuxiliaryLabelError("label_bound must be a month-representable date")
    return stamp.to_period("M")


def _timestamp(value: DateLike, label: str) -> pd.Timestamp:
    if isinstance(value, pd.Period):
        return value.to_timestamp(how="end")
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise AuxiliaryLabelError(f"{label} must be a valid timestamp") from error
    if pd.isna(stamp):
        raise AuxiliaryLabelError(f"{label} must be a valid timestamp")
    return stamp


def build_auxiliary_labels(
    levels: pd.DataFrame,
    *,
    horizon: int,
    target_node: str,
    auxiliary_nodes: Sequence[str],
    label_bound: DateLike = VALIDATION_LABEL_BOUND,
    endpoint_known_at: pd.DataFrame | None = None,
    label_known_by: DateLike | None = None,
    proxy_nodes: Sequence[str] = (),
) -> AuxiliaryLabels:
    """Build D.1's label table for one horizon.

    ``levels`` is the adopted level representation ``r`` — log for the log-class
    series, raw for the rate/index classes — on a continuous monthly
    ``PeriodIndex``, one column per node.  Nothing is transformed here.

    ``label_bound`` is the last month a label endpoint may reach; it defaults to
    PR-3.14's validation boundary, so a label whose ``t + h`` has not been
    realised inside the validation period is dropped rather than computed.

    ``endpoint_known_at`` and ``label_known_by`` are the publication policy: one
    publication date per node and month, and the date the fitting information
    set was closed (the fold's first forecast origin).  Both endpoints must have
    been published by then.  Supply both or neither; supplying one alone is a
    caller error rather than a silent "everything is published".

    ``proxy_nodes`` names the DU-001 oldest-vintage proxies.  Their columns are
    tagged in ``proxy_mask`` and admitted by that tag; the tag is the record and
    is not an ordinary publication claim.
    """
    steps = _check_horizon(horizon)
    months = _monthly_index(levels, "levels")
    if not isinstance(target_node, str) or not target_node:
        raise AuxiliaryLabelError("target_node must be a nonempty string")
    auxiliary = tuple(auxiliary_nodes)
    if not auxiliary:
        raise AuxiliaryLabelError("at least one auxiliary node is required")
    if any(not isinstance(node, str) or not node for node in auxiliary):
        raise AuxiliaryLabelError("auxiliary nodes must be nonempty strings")
    if len(set(auxiliary)) != len(auxiliary):
        raise AuxiliaryLabelError("auxiliary nodes must be unique")
    if target_node in auxiliary:
        raise AuxiliaryLabelError("the target node cannot also be an auxiliary node")
    nodes = (target_node, *auxiliary)
    values = _matrix(levels, nodes, "levels")
    count, columns = values.shape

    labels = np.full((count, columns), np.nan, dtype=np.float64)
    endpoint = np.zeros((count, columns), dtype=bool)
    if count > steps:
        head = values[: count - steps]
        tail = values[steps:]
        change = (tail - head) / steps
        change[:, 0] *= ANNUALISED_TARGET_SCALE
        labels[: count - steps] = change
        endpoint[: count - steps] = np.isfinite(head) & np.isfinite(tail)

    bound = _bound_period(label_bound)
    endpoint_month = pd.PeriodIndex([month + steps for month in months], freq="M")
    endpoint &= np.asarray(endpoint_month <= bound, dtype=bool)[:, None]

    presence = np.isfinite(values)
    publication = np.ones((count, columns), dtype=bool)
    if endpoint_known_at is not None:
        if label_known_by is None:
            raise AuxiliaryLabelError("endpoint_known_at requires label_known_by")
        known = _known_matrix(endpoint_known_at, nodes, months)
        cutoff = np.datetime64(_timestamp(label_known_by, "label_known_by"), "ns")
        origin_known = known <= cutoff                 # NaT compares False: fails closed
        endpoint_known = np.zeros((count, columns), dtype=bool)
        if count > steps:
            endpoint_known[: count - steps] = known[steps:] <= cutoff
        publication = origin_known & endpoint_known
    elif label_known_by is not None:
        raise AuxiliaryLabelError("label_known_by requires endpoint_known_at")

    proxy = np.zeros((count, columns), dtype=bool)
    for node in proxy_nodes:
        if node not in nodes:
            raise AuxiliaryLabelError(f"proxy node {node!r} is not a target of this table")
        proxy[:, nodes.index(node)] = True

    admitted = endpoint & presence & (publication | proxy)
    labels = np.where(admitted, labels, np.nan)
    return AuxiliaryLabels(
        horizon=steps,
        target_node=target_node,
        auxiliary_nodes=auxiliary,
        labels=torch.from_numpy(labels).to(torch.float32),
        endpoint_mask=torch.from_numpy(endpoint),
        publication_mask=torch.from_numpy(publication),
        presence_mask=torch.from_numpy(presence),
        proxy_mask=torch.from_numpy(proxy),
    )
