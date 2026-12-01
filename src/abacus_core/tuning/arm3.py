"""Arm 3 of the graph ablation: independent BH on lag-1 Spearman.

Arm 3 keeps Arm 1's fold, horizon, floor and candidate family and replaces
only the estimator.  DU-016 (superseding D-112 and PR-8.2): the graph is the
BH survivors of the lag-1 Spearman p-values over that family, at
``q = BH_Q = 0.05``.  Empty after BH uses D-028's ``fallback_edgeset`` on Arm
3's own ``z``, wrapped ``arm="arm3"``.  Arm 1's survivor count is reported as
a fact and never selects edges.

The scoring rule is fixed (issues #116, #117, DU-016):

1. score each candidate pair by the lag-1 Spearman of ``cause`` with
   ``effect`` over the fold's training rows, pairwise complete, keeping a
   non-finite result in the ledger and out of BH;
2. run the caller's ``fdr`` (the notebook's ``bh_select``) on the finite
   p-values;
3. keep the BH survivors in family order; when none survive, call
   ``fallback`` on this ``z``.

It deliberately does not:

* re-estimate Arm 1 — the :class:`~abacus_core.tuning.graph.GraphRecord` is an
  input and its final graph is never recomputed here;
* choose ``k`` — ``len(record.raw_survivors)`` is a report fact, not a cut;
* share Arm 1's fallback graph — empty after BH is Arm 3's own D-028;
* copy BH or Spearman — the caller supplies ``corr``, ``fdr`` and
  ``fallback``;
* touch the filesystem, the notebook or Granger code.

:func:`top_k_edges` remains for tests and is unused by :func:`arm3_graph`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Protocol, TypeAlias

import numpy as np
import pandas as pd

from ..experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from ..model.edges import EdgeIndex, build_edge_index
from ..timing import FoldWindow
from .controls import digest_of_graph
from .graph import GraphRecord
from .registry import BH_Q

__all__ = (
    "SPEARMAN_LAG",
    "MIN_OBSERVATIONS",
    "REPORT_SCHEMA",
    "BH_Q",
    "RankedEdges",
    "Arm3Graph",
    "spearman_scores",
    "top_k_edges",
    "arm3_graph",
)

#: The lag the frozen Arm 3 rule prescribes: ``cause[t-1]`` against ``effect[t]``.
SPEARMAN_LAG: Final[int] = 1

#: The notebook's ``MIN_CORR_OBS`` and ``registry.FALLBACK_MIN_OBSERVATIONS``.
#: Arm 3 never applies it — ``corr`` owns the floor — but the module states the
#: value it is matched against so a drift is visible in one place.
MIN_OBSERVATIONS: Final[int] = 30

#: Schema tag of the per-key report dict.
REPORT_SCHEMA: Final[str] = "abacus-arm3-report-v1"

#: The notebook's ``lead_lag_spearman``: ``(rho, p_value, n_obs)``.  The
#: independent oracle in ``tests/shared/test_arm3_spearman_oracle.py`` returns
#: the bare statistic instead, which :func:`_triple_of` accepts.  The alias is a
#: string because ``pd.Series`` is not subscriptable at run time in this pin.
_CorrelationFn: TypeAlias = (
    "Callable[[pd.Series[float], pd.Series[float], pd.PeriodIndex], tuple[float, float, int] | float]"
)

class _FdrFn(Protocol):
    """The notebook's ``bh_select(p, q=BH_Q) -> (reject, adjusted)``."""

    def __call__(self, p: Sequence[float], q: float = ...) -> object: ...


class _FallbackFn(Protocol):
    """The notebook's ``fallback_edgeset(z, fold, h, nodes, overlap_pairs)``."""

    def __call__(
        self,
        z: pd.DataFrame | Mapping[str, pd.Series[float]],
        fold: FoldWindow,
        horizon: int,
        nodes: Sequence[str],
        overlap_pairs: Sequence[tuple[str, str]],
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class RankedEdges:
    """One family's top-``k`` ranking, with the threshold reported beside it.

    ``threshold`` is ``|rho|`` of the last pair actually returned, so a short
    ``k`` reports the weakest pair it kept rather than an absent k-th.  It is
    NaN when nothing was returned, and tests write that as ``None`` because
    NaN is not JSON.  :func:`arm3_graph` does not call this type.
    """

    edges: tuple[tuple[str, str], ...]
    threshold: float
    ties_at_threshold: int
    short: bool
    fallback_shared: bool
    n_scored_pairs: int


@dataclass(frozen=True)
class Arm3Graph:
    """Arm 3's graph for one key: the contract object, its tensors and the report."""

    edgeset: EdgeSet
    edge_index: EdgeIndex
    report: Mapping[str, object]


def _rho_of(result: tuple[float, float, int] | float) -> float:
    """The statistic out of a ``lead_lag_spearman`` result, or a bare score."""
    if isinstance(result, tuple):
        return float(result[0])
    return float(result)


def _triple_of(result: tuple[float, float, int] | float) -> tuple[float, float, int]:
    """``(rho, p, n)`` from ``lead_lag_spearman``, or a bare rho with a NaN p."""
    if isinstance(result, tuple):
        rho = float(result[0])
        p_value = float(result[1]) if len(result) > 1 else float("nan")
        n_obs = int(result[2]) if len(result) > 2 else 0
        return rho, p_value, n_obs
    return float(result), float("nan"), 0


def spearman_scores(
    family: Sequence[tuple[str, str]],
    z: pd.DataFrame | Mapping[str, pd.Series[float]],
    rows: pd.PeriodIndex,
    corr: _CorrelationFn,
) -> dict[tuple[str, str], tuple[float, float, int]]:
    """Score every pair in ``family``, in the order given, one triple per pair.

    ``corr`` is the caller's lag-1 Spearman: it aligns ``cause[t-1]`` with
    ``effect[t]`` over ``rows``, applies the 30-observation floor and the
    constant-side guard, and returns ``(rho, p_value, n_obs)``.  A pair it
    cannot score stays in the ledger with a non-finite rho and p rather than
    being dropped.  :func:`arm3_graph` feeds only finite p-values to BH;
    :func:`top_k_edges` still ranks by rho for tests.
    """
    scores: dict[tuple[str, str], tuple[float, float, int]] = {}
    for cause, effect in family:
        scores[(cause, effect)] = _triple_of(corr(z[cause], z[effect], rows))
    return scores


def top_k_edges(
    scores: Mapping[tuple[str, str], float | tuple[float, float, int]], k: int
) -> RankedEdges:
    """Rules 3-8 of the Arm 3 oracle: rank, keep the first ``k``, report the rest.

    The sort key is ``(-abs(rho), cause, effect)``, so ties break
    alphabetically and the result cannot depend on the family's order.  ``k``
    past the number of scored pairs keeps everything scored and sets
    ``short``; ``k == 0`` is the shared-fallback marker, with no edges, a NaN
    threshold and no ties.  Unused by :func:`arm3_graph` after DU-016.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    scored = [(pair, _rho_of(rho)) for pair, rho in scores.items() if math.isfinite(_rho_of(rho))]
    if k == 0:
        return RankedEdges((), float("nan"), 0, False, True, len(scored))
    ordered = sorted(scored, key=lambda item: (-abs(item[1]), item[0][0], item[0][1]))
    selected = ordered[:k]
    if not selected:
        return RankedEdges((), float("nan"), 0, True, False, 0)
    threshold = abs(selected[-1][1])
    ties = sum(1 for _pair, rho in ordered if abs(rho) == threshold)
    return RankedEdges(
        edges=tuple(pair for pair, _rho in selected),
        threshold=threshold,
        ties_at_threshold=ties,
        short=len(ordered) < k,
        fallback_shared=False,
        n_scored_pairs=len(ordered),
    )


def _bh_survivors(
    scores: Mapping[tuple[str, str], tuple[float, float, int]],
    family: Sequence[tuple[str, str]],
    fdr: _FdrFn,
) -> tuple[tuple[str, str], ...]:
    """BH survivors in family order, from finite Spearman p-values only."""
    finite = [pair for pair in family if math.isfinite(scores[pair][1])]
    if not finite:
        return ()
    p_values = [scores[pair][1] for pair in finite]
    selected = fdr(p_values, BH_Q)
    reject = selected[0] if isinstance(selected, tuple) else selected
    flags = np.asarray(reject, dtype=bool).reshape(-1)
    if flags.size != len(finite):
        raise ValueError(f"fdr returned {flags.size} decisions for {len(finite)} p-values")
    kept = [pair for pair, keep in zip(finite, flags.tolist()) if keep]
    return tuple(sorted(kept))


def _as_edgeset(result: object) -> EdgeSet:
    """The EdgeSet out of ``fallback_edgeset``, which may also return a record."""
    if isinstance(result, EdgeSet):
        return result
    if isinstance(result, tuple) and result and isinstance(result[0], EdgeSet):
        return result[0]
    raise TypeError("fallback must return an EdgeSet or an (EdgeSet, record) pair")


def arm3_graph(
    *,
    record: GraphRecord,
    z: pd.DataFrame | Mapping[str, pd.Series[float]],
    fold: FoldWindow,
    horizon: int,
    nodes: Sequence[str],
    overlap_pairs: Sequence[tuple[str, str]],
    rows: pd.PeriodIndex,
    corr: _CorrelationFn,
    fdr: _FdrFn,
    fallback: _FallbackFn,
) -> Arm3Graph:
    """Arm 3's graph for one ``(fold, horizon, floor)`` key.

    The family is ``record.candidates``; there is no second family to pass.
    BH runs on the finite Spearman p-values of that family.  Empty after BH
    calls ``fallback`` on this ``z`` and tags the EdgeSet ``arm="arm3"``.
    ``len(record.raw_survivors)`` is reported as ``n_arm1_survivors`` and does
    not select edges.
    """
    if record.horizon != horizon:
        raise ContractViolation(
            f"record horizon {record.horizon} is not the requested horizon {horizon}"
        )
    if record.fold_id != fold.fold_id:
        raise ContractViolation(
            f"record fold {record.fold_id} is not the requested fold {fold.fold_id}"
        )
    k = len(record.raw_survivors)
    if record.fallback != (k == 0):
        raise ContractViolation(
            f"record fallback flag is {record.fallback} but its {k} raw survivors "
            f"say the shared fallback is {'on' if k == 0 else 'off'}"
        )
    node_order = tuple(str(node) for node in nodes)
    scores = spearman_scores(record.candidates, z, rows, corr)
    survivors = _bh_survivors(scores, record.candidates, fdr)
    used_fallback = not survivors
    if used_fallback:
        edgeset = _as_edgeset(fallback(z, fold, horizon, nodes, overlap_pairs))
        if edgeset.arm != "arm3":
            edgeset = replace(edgeset, arm="arm3")
    else:
        edgeset = EdgeSet(
            fold=fold,
            edges=survivors,
            estimator="correlation",
            arm="arm3",
            lag_order=SPEARMAN_LAG,
            estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, horizon),
            horizon=horizon,
            statistic={pair: scores[pair][0] for pair in survivors},
            p_value={pair: scores[pair][1] for pair in survivors},
            excluded_pairs=frozenset((cause, effect) for cause, effect in overlap_pairs),
        )
    edge_index = build_edge_index(edgeset, node_order)
    n_scored = sum(1 for _pair, (_rho, p_value, _n) in scores.items() if math.isfinite(p_value))
    report: dict[str, object] = {
        "schema": REPORT_SCHEMA,
        "arm": "arm3",
        "horizon": horizon,
        "fold_id": fold.fold_id,
        "floor": record.floor,
        "n_arm1_survivors": k,
        "n_scored_pairs": n_scored,
        "fallback": used_fallback,
        "n_edges": len(edgeset.edges),
        "graph_digest": digest_of_graph(
            edge_index.edge_index, edge_index.edge_type, node_order
        ),
    }
    return Arm3Graph(edgeset=edgeset, edge_index=edge_index, report=report)
