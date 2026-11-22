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

The DU-001 oldest-vintage proxy is the one allowed exception, and it is bounded
by date rather than by a tag.  A series listed in ``proxy_nodes`` is admitted as
a proxy at a month only while that month's as-of date precedes the series' first
archived vintage ``FV_s``; from ``FV_s`` onward the ordinary publication rule
applies again, so an unpublished value is masked.  The admitted value must be
the oldest vintage itself — the caller supplies it and the module verifies it —
because "the latest level with the mask switched off" is exactly what DU-001
forbids.  CPI is the target node and is proxied on the same terms as any other
series.

Each endpoint is admitted on its own terms, because the label reads two months::

    origin_ok   = origin published by the cutoff   | origin is a verified proxy
    endpoint_ok = endpoint published by the cutoff | endpoint is a verified proxy
    admitted    = endpoint & presence & origin_ok & endpoint_ok

A single flag computed on the origin row cannot stand in for both: the origin's
proxy says nothing about ``t + h``, so a pre-vintage origin would be trained on a
later revision of the endpoint.  The two checks are therefore separate, and the
mixed case is legitimate — an origin that only the proxy can supply beside an
endpoint the publication cutoff already covers.

Purity
------
Levels, horizon and node names in; labels and masks out.  No I/O, no fitting,
no scaler, no fold.  The training-label as-of vintage is the caller's choice
(``label_known_by``), so this module cannot silently reach a later vintage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor

from ..temporal import first_disclosed, validate_events
from ..timing import VALIDATION_LABEL_BOUND
from .ar_skip import ANNUALISATION, AR_HORIZONS

__all__ = (
    "ANNUALISED_TARGET_SCALE",
    "AuxLevels",
    "AuxiliaryLabelError",
    "AuxiliaryLabels",
    "build_auxiliary_labels",
    "first_release_levels",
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
    publication_mask: Tensor    # [months, 1 + K] bool; origin AND endpoint published
    origin_publication_mask: Tensor    # [months, 1 + K] bool; the origin month only
    endpoint_publication_mask: Tensor  # [months, 1 + K] bool; the t + h month only
    presence_mask: Tensor       # [months, 1 + K] bool
    proxy_mask: Tensor          # [months, 1 + K] bool; the ORIGIN's proxy
    endpoint_proxy_mask: Tensor  # [months, 1 + K] bool; the t + h endpoint's proxy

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
        for name in (
            "endpoint_mask",
            "publication_mask",
            "origin_publication_mask",
            "endpoint_publication_mask",
            "presence_mask",
            "proxy_mask",
            "endpoint_proxy_mask",
        ):
            mask = getattr(self, name)
            if mask.dtype != torch.bool or mask.shape != self.labels.shape:
                raise AuxiliaryLabelError(f"{name} must be a bool tensor shaped like labels")
        if not bool(
            torch.equal(
                self.publication_mask,
                self.origin_publication_mask & self.endpoint_publication_mask,
            )
        ):
            raise AuxiliaryLabelError("publication_mask must be both endpoints published")
        if bool(torch.isnan(self.labels[self.fit_mask]).any()):
            raise AuxiliaryLabelError("an admitted label is NaN")

    @property
    def node_ids(self) -> tuple[str, ...]:
        """Column order: the CPI target first, then the auxiliary nodes."""
        return (self.target_node, *self.auxiliary_nodes)

    @property
    def fit_mask(self) -> Tensor:
        """D.1 + D.052 + DU-001: endpoint available, node present, both endpoints admitted.

        Each endpoint is admitted on its own: ``origin_publication_mask |
        proxy_mask`` for the origin and ``endpoint_publication_mask |
        endpoint_proxy_mask`` for ``t + h``.  ``publication_mask`` is their
        conjunction — the ordinary claim that both endpoints were published — and
        the two proxies are DU-001's date-bounded, value-verified oldest-vintage
        fallback for each endpoint separately.  A proxied origin therefore cannot
        carry an endpoint that is merely unpublished, while an origin the proxy
        supplies beside an already-published endpoint is admitted.
        """
        origin_ok = self.origin_publication_mask | self.proxy_mask
        endpoint_ok = self.endpoint_publication_mask | self.endpoint_proxy_mask
        return self.endpoint_mask & self.presence_mask & origin_ok & endpoint_ok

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
    proxy_first_vintage: Mapping[str, DateLike] | None = None,
    proxy_oldest_levels: pd.DataFrame | None = None,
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

    ``proxy_nodes`` names series that may use DU-001's oldest-vintage fallback.
    DU-001 is narrower than a permanent tag: a series is proxied at a month only
    while that month's as-of date — the end of the month, the date at which the
    month's own information set is complete — precedes the series' first archived
    vintage ``FV_s``.  From ``FV_s`` onward the ordinary publication rule applies
    again, so an unpublished value is masked rather than admitted.  The caller
    therefore supplies ``proxy_first_vintage`` (``FV_s`` per node) and
    ``proxy_oldest_levels`` (that vintage's values on the same month grid): an
    admitted proxy must *be* the oldest vintage, and a claim the inputs cannot
    verify raises instead of being admitted silently.  Each endpoint of the label
    is admitted on its own, so the origin's proxy never stands in for the
    endpoint's publication and the endpoint's proxy never stands in for the
    origin's.  CPI is not excluded — it is the target node and may be proxied on
    exactly the same terms as any other series.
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
    origin_known = np.ones((count, columns), dtype=bool)
    endpoint_known = np.ones((count, columns), dtype=bool)
    if endpoint_known_at is not None:
        if label_known_by is None:
            raise AuxiliaryLabelError("endpoint_known_at requires label_known_by")
        known = _known_matrix(endpoint_known_at, nodes, months)
        cutoff = np.datetime64(_timestamp(label_known_by, "label_known_by"), "ns")
        origin_known = known <= cutoff                 # NaT compares False: fails closed
        endpoint_known = np.zeros((count, columns), dtype=bool)
        if count > steps:
            endpoint_known[: count - steps] = known[steps:] <= cutoff
    elif label_known_by is not None:
        raise AuxiliaryLabelError("label_known_by requires endpoint_known_at")
    publication = origin_known & endpoint_known

    proxy = _proxy_mask(
        months,
        nodes,
        values,
        proxy_nodes=proxy_nodes,
        proxy_first_vintage=proxy_first_vintage,
        proxy_oldest_levels=proxy_oldest_levels,
        label_known_by=label_known_by,
    )
    endpoint_proxy = _shift_to_endpoint(proxy, steps)

    origin_ok = origin_known | proxy
    endpoint_ok = endpoint_known | endpoint_proxy
    admitted = endpoint & presence & origin_ok & endpoint_ok
    labels = np.where(admitted, labels, np.nan)
    return AuxiliaryLabels(
        horizon=steps,
        target_node=target_node,
        auxiliary_nodes=auxiliary,
        labels=torch.from_numpy(labels).to(torch.float32),
        endpoint_mask=torch.from_numpy(endpoint),
        publication_mask=torch.from_numpy(publication),
        origin_publication_mask=torch.from_numpy(origin_known),
        endpoint_publication_mask=torch.from_numpy(endpoint_known),
        presence_mask=torch.from_numpy(presence),
        proxy_mask=torch.from_numpy(proxy),
        endpoint_proxy_mask=torch.from_numpy(endpoint_proxy),
    )


def _shift_to_endpoint(mask: NDArray[np.bool_], steps: int) -> NDArray[np.bool_]:
    """Move a per-month mask to the origin rows whose ``t + steps`` endpoint it describes.

    A cell at ``t + steps`` becomes the cell at origin ``t``; the last ``steps``
    origins have no endpoint on the grid and stay False, which is the same rule
    ``endpoint_mask`` applies.
    """
    count = mask.shape[0]
    shifted = np.zeros_like(mask)
    if count > steps:
        shifted[: count - steps] = mask[steps:]
    return shifted


def _proxy_mask(
    months: pd.PeriodIndex,
    nodes: tuple[str, ...],
    values: NDArray[np.float64],
    *,
    proxy_nodes: Sequence[str],
    proxy_first_vintage: Mapping[str, DateLike] | None,
    proxy_oldest_levels: pd.DataFrame | None,
    label_known_by: DateLike | None = None,
) -> NDArray[np.bool_]:
    """DU-001's date-bounded oldest-vintage admission, one cell per (month, node).

    A cell is proxied only when that month's as-of date precedes the series'
    first vintage, so the mask genuinely varies by month and stops at ``FV_s``
    rather than tagging the whole column.  The window is also bounded by
    ``label_known_by``: a first vintage later than the cutoff must not admit
    months the publication mask excludes.  Every admitted cell is checked against
    the supplied oldest vintage: admitting the latest revision with the mask
    switched off is exactly what DU-001 forbids.

    The same mask serves both endpoints of a label: applied to the origin months
    it is ``proxy_mask``, and shifted by ``h`` it is ``endpoint_proxy_mask``, so
    the endpoint's claim carries the identical date window *and* the identical
    value-equality verification.  A date window alone would leave the leak open
    through the endpoint branch.
    """
    count, columns = values.shape
    proxy = np.zeros((count, columns), dtype=bool)
    requested = tuple(proxy_nodes)
    if not requested:
        return proxy
    for node in requested:
        if node not in nodes:
            raise AuxiliaryLabelError(f"proxy node {node!r} is not a target of this table")
    if len(set(requested)) != len(requested):
        raise AuxiliaryLabelError("proxy nodes must be unique")
    if proxy_first_vintage is None:
        raise AuxiliaryLabelError(
            "a DU-001 proxy needs the series' first vintage (proxy_first_vintage); "
            "a proxy cannot be admitted without the date that bounds it"
        )
    if proxy_oldest_levels is None:
        raise AuxiliaryLabelError(
            "a DU-001 proxy needs the oldest vintage's values (proxy_oldest_levels); "
            "a proxy cannot be admitted without verifying the value it admits"
        )
    missing = [node for node in requested if node not in proxy_first_vintage]
    extra = [node for node in proxy_first_vintage if node not in set(requested)]
    if missing or extra:
        raise AuxiliaryLabelError(
            f"proxy_first_vintage must name exactly the proxy nodes; missing {missing}, "
            f"unexpected {extra}"
        )
    oldest = _matrix(proxy_oldest_levels, requested, "proxy_oldest_levels")
    if not isinstance(proxy_oldest_levels.index, pd.PeriodIndex) or not (
        proxy_oldest_levels.index.equals(months)
    ):
        raise AuxiliaryLabelError("proxy_oldest_levels must share the levels month grid")

    as_of = np.asarray([month.end_time for month in months], dtype="datetime64[ns]")
    cutoff = (
        None
        if label_known_by is None
        else np.datetime64(_timestamp(label_known_by, "label_known_by"), "ns")
    )
    for node in requested:
        column = nodes.index(node)
        first_vintage = np.datetime64(_timestamp(proxy_first_vintage[node], "proxy_first_vintage"), "ns")
        window = as_of < first_vintage
        if cutoff is not None:
            window &= as_of <= cutoff
        admitted = window & np.isfinite(values[:, column])
        if not bool(admitted.any()):
            continue
        oldest_column = oldest[:, requested.index(node)]
        if not bool(np.array_equal(values[admitted, column], oldest_column[admitted])):
            offending = int(np.flatnonzero(admitted & (values[:, column] != oldest_column))[0])
            raise AuxiliaryLabelError(
                f"proxy node {node!r} is not the oldest vintage at {months[offending]}: "
                f"the supplied level {values[offending, column]!r} differs from the oldest "
                f"vintage value {oldest_column[offending]!r}"
            )
        proxy[admitted, column] = True
    return proxy


@dataclass(frozen=True, slots=True, eq=False)
class AuxLevels:
    """First-release level table and its publication dates, on one month grid.

    ``levels`` is the represented first release, ``endpoint_known_at`` the latest
    first-print date inside each month, ``oldest_levels`` the represented oldest
    vintage (the DU-001 proxy's value).  Columns are the nodes, CPI first.
    ``nulled_cells`` lists the pre-first-vintage cells set to NaN because the
    oldest vintage does not hold them.
    """

    levels: pd.DataFrame
    endpoint_known_at: pd.DataFrame
    oldest_levels: pd.DataFrame
    nulled_cells: tuple[tuple[str, pd.Period], ...]


def first_release_levels(
    events_by_series: Mapping[str, pd.DataFrame],
    months: pd.PeriodIndex,
    *,
    nodes: Sequence[str],
    first_vintages: Mapping[str, DateLike],
    aggregate: Callable[[str, pd.DataFrame], pd.DataFrame],
    represent: Callable[[pd.DataFrame], pd.DataFrame],
) -> AuxLevels:
    """Build the first-release levels D.1's labels are cut from (CPI's own rule, every node).

    ``aggregate(series, events)`` returns the monthly frame (``ref_month``,
    ``value``, ``last_known_at``) for one series' events; ``represent(wide)``
    maps the wide monthly table to the adopted level representation.  The caller
    passes the same functions features use, so labels and features aggregate
    alike.  A month the events do not cover stays NaN: nothing is forward-filled.

    ``first_vintages`` (DU-001's ``FV_s``) marks cells before a series' first
    vintage.  Such a cell the oldest vintage lacks cannot be verified as a proxy,
    so it is set to NaN and listed in ``nulled_cells``.
    """
    columns = tuple(nodes)
    first: dict[str, pd.Series[float]] = {}
    oldest: dict[str, pd.Series[float]] = {}
    known: dict[str, pd.Series[pd.Timestamp]] = {}
    for node in columns:
        events = validate_events(events_by_series[node])
        earliest = events.loc[events["known_at"] == events["known_at"].min()]
        first_month = aggregate(node, first_disclosed(events)).drop_duplicates("ref_month")
        first_month = first_month.set_index("ref_month").reindex(months)
        first[node] = first_month["value"].astype(float)
        known[node] = pd.to_datetime(first_month["last_known_at"])
        oldest_month = aggregate(node, earliest).drop_duplicates("ref_month")
        oldest[node] = oldest_month.set_index("ref_month").reindex(months)["value"].astype(float)
    levels = represent(pd.DataFrame(first, index=months, columns=list(columns)))
    oldest_levels = represent(pd.DataFrame(oldest, index=months, columns=list(columns)))
    as_of = np.asarray([month.end_time for month in months], dtype="datetime64[ns]")
    nulled: list[tuple[str, pd.Period]] = []
    for node in columns:
        if node not in first_vintages:
            continue
        before = as_of < np.datetime64(_timestamp(first_vintages[node], "first_vintages"), "ns")
        gap = before & levels[node].notna().to_numpy() & oldest_levels[node].isna().to_numpy()
        levels.loc[gap, node] = np.nan
        nulled.extend((node, months[index]) for index in np.flatnonzero(gap))
    return AuxLevels(
        levels=levels,
        endpoint_known_at=pd.DataFrame(known, index=months, columns=list(columns)),
        oldest_levels=oldest_levels,
        nulled_cells=tuple(nulled),
    )
