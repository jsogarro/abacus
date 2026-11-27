"""Arm 3 of the graph ablation: the correlation-matched graph.

Arm 3 keeps Arm 1's fold, horizon, floor and candidate family and replaces only
the estimator: the graph becomes the ``k`` strongest lag-1 Spearman pairs, with
``k`` equal to the number of edges Arm 1's own BH filter kept.  The ranking rule
is fixed (issues #116, #117):

1. score each candidate pair by the lag-1 Spearman correlation of ``cause``
   with ``effect`` over the fold's training rows, pairwise complete, keeping a
   non-finite rho in the ledger and out of the ranking;
2. rank by ``(-abs(rho), cause, effect)`` so the order never depends on the
   order the family happened to be listed in;
3. keep the first ``k``, and report the k-th ``|rho|`` as a threshold without
   ever cutting on it.

It deliberately does not:

* re-estimate Arm 1 — the :class:`~abacus_core.tuning.graph.GraphRecord` is an
  input and its final graph is never recomputed here;
* choose ``k`` — the record's raw survivor count is the only source, and the
  record's own final edge count is ignored;
* fall back to a second family — when ``k`` is zero Arm 3 shares Arm 1's final
  graph instead of inventing one;
* compute a correlation of its own — the caller supplies ``corr`` (the
  notebook's ``lead_lag_spearman``), so this module carries no lag alignment,
  no minimum-observation rule and no constant-series guard of its own;
* touch the filesystem, the notebook or Granger code.

The result is an :class:`Arm3Graph`: the ``EdgeSet``, the tensors built from it
by :func:`abacus_core.model.edges.build_edge_index`, and a plain-dict report of
facts with no analysis in it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

import pandas as pd

from ..experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from ..model.edges import EdgeIndex, build_edge_index
from ..timing import FoldWindow
from .controls import digest_of_graph
from .graph import GraphRecord

__all__ = (
    "SPEARMAN_LAG",
    "MIN_OBSERVATIONS",
    "REPORT_SCHEMA",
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
#: the bare statistic instead, which :func:`_rho_of` accepts.  The alias is a
#: string because ``pd.Series`` is not subscriptable at run time in this pin.
_CorrelationFn: TypeAlias = (
    "Callable[[pd.Series[float], pd.Series[float], pd.PeriodIndex], tuple[float, float, int]]"
)


@dataclass(frozen=True, slots=True)
class RankedEdges:
    """One family's top-``k`` ranking, with the threshold reported beside it.

    ``threshold`` is ``|rho|`` of the last pair actually returned, so a short
    ``k`` reports the weakest pair it kept rather than an absent k-th.  It is
    NaN when nothing was returned, and :func:`arm3_graph` writes that as
    ``None`` because NaN is not JSON.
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


def spearman_scores(
    family: Sequence[tuple[str, str]],
    z: pd.DataFrame | Mapping[str, pd.Series[float]],
    rows: pd.PeriodIndex,
    corr: _CorrelationFn,
) -> dict[tuple[str, str], float]:
    """Score every pair in ``family``, in the order given, one entry per pair.

    ``corr`` is the caller's lag-1 Spearman: it aligns ``cause[t-1]`` with
    ``effect[t]`` over ``rows``, applies the 30-observation floor and the
    constant-side guard, and returns ``(rho, p_value, n_obs)``.  A pair it
    cannot score stays in the ledger with a non-finite rho rather than being
    dropped, so the caller can see how much of the family was testable;
    :func:`top_k_edges` is what excludes those pairs from the ranking, and
    :class:`RankedEdges.n_scored_pairs` is their complement.
    """
    scores: dict[tuple[str, str], float] = {}
    for cause, effect in family:
        scores[(cause, effect)] = _rho_of(corr(z[cause], z[effect], rows))
    return scores


def top_k_edges(scores: Mapping[tuple[str, str], float], k: int) -> RankedEdges:
    """Rules 3-8 of the Arm 3 oracle: rank, keep the first ``k``, report the rest.

    The sort key is ``(-abs(rho), cause, effect)``, so ties break
    alphabetically and the result cannot depend on the family's order.  ``k``
    past the number of scored pairs keeps everything scored and sets
    ``short``; ``k == 0`` is the shared-fallback marker, with no edges, a NaN
    threshold and no ties.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    scored = [(pair, rho) for pair, rho in scores.items() if math.isfinite(rho)]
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
    arm1_edgeset: EdgeSet,
    arm1_edge_index: EdgeIndex,
    arm1_fallback: bool,
) -> Arm3Graph:
    """Arm 3's graph for one ``(fold, horizon, floor)`` key.

    ``k`` is ``len(record.raw_survivors)`` — Arm 1's BH survivor count, not its
    final edge count and not a parameter — and the family is
    ``record.candidates``; there is no second family to pass, which is what
    makes "one family, not two" true by construction.  A ``k`` of zero means
    Arm 1 itself fell back to Spearman, so Arm 3 shares Arm 1's final graph
    unchanged: no second estimate, no new ``EdgeSet``, and ``fallback_shared``
    in the report.  When ``k`` is zero nothing is scored, so
    ``n_scored_pairs`` is 0 rather than the family's size.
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

    if k == 0:
        # The marker comes from the same rule as ``top_k_edges(..., 0)``
        # rather than a second hand-built copy of it.
        ranked = top_k_edges({}, 0)
        edgeset = arm1_edgeset
        edge_index = arm1_edge_index
    else:
        scores = spearman_scores(record.candidates, z, rows, corr)
        ranked = top_k_edges(scores, k)
        edgeset = EdgeSet(
            fold=fold,
            edges=ranked.edges,
            estimator="correlation",
            arm="arm3",
            lag_order=SPEARMAN_LAG,
            estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, horizon),
            horizon=horizon,
            statistic={pair: scores[pair] for pair in ranked.edges},
            excluded_pairs=frozenset((cause, effect) for cause, effect in overlap_pairs),
        )
        edge_index = build_edge_index(edgeset, node_order)

    report: dict[str, object] = {
        "schema": REPORT_SCHEMA,
        "arm": "arm3",
        "horizon": horizon,
        "fold_id": fold.fold_id,
        "floor": record.floor,
        "k_matched": k,
        "n_scored_pairs": ranked.n_scored_pairs,
        "threshold": None if math.isnan(ranked.threshold) else float(ranked.threshold),
        "ties_at_threshold": ranked.ties_at_threshold,
        "short": ranked.short,
        "fallback_shared": ranked.fallback_shared,
        "arm1_fallback": bool(arm1_fallback),
        "n_edges": len(edgeset.edges),
        "graph_digest": digest_of_graph(
            edge_index.edge_index, edge_index.edge_type, node_order
        ),
    }
    return Arm3Graph(edgeset=edgeset, edge_index=edge_index, report=report)
