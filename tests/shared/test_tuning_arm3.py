"""Arm 3: independent BH on lag-1 Spearman p-values (DU-016).

Every expectation here is a rule stated in ``tests/shared/test_arm3_spearman_oracle.py``
applied to a hand-built ``GraphRecord``: the family is the record's candidate
list, selection is BH on finite Spearman p-values at ``q = BH_Q``, and empty
after BH is D-028 on this ``z`` with ``arm="arm3"``.  ``k`` is a report fact.
"""
import math
import unittest

import numpy as np
import pandas as pd

from abacus_core.experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from abacus_core.model.edges import EdgeKey, build_edge_index
from abacus_core.timing import FoldWindow
from abacus_core.tuning import graph as graph_module
from abacus_core.tuning.arm3 import (
    BH_Q,
    MIN_OBSERVATIONS,
    REPORT_SCHEMA,
    SPEARMAN_LAG,
    arm3_graph,
    spearman_scores,
    top_k_edges,
)
from abacus_core.tuning.controls import digest_of_graph
from abacus_core.tuning.graph import GraphRecord
from abacus_core.tuning.registry import BH_Q as REGISTRY_BH_Q

NODES = ("ALPHA", "BETA", "GAMMA", "DELTA")
HORIZON = 6
FOLD_ID = 3
FLOOR = 30
MONTHS = 60
SEED = 20221126


def family(nodes=NODES):
    """Every ordered pair with distinct ends, in the order the notebook builds it."""
    return tuple((cause, effect) for cause in nodes for effect in nodes if cause != effect)


FAMILY = family()


def fold(fold_id: int = FOLD_ID) -> FoldWindow:
    months = tuple(pd.date_range("1990-01-31", periods=140, freq="ME"))
    return FoldWindow(
        train_positions=tuple(range(0, 109)),
        validation_positions=(),
        test_positions=tuple(range(120, 132)),
        purge_positions=tuple(range(109, 115)),
        embargo_positions=tuple(range(115, 120)),
        month_ends=months,
        policy_identity="a" * 64,
        fold_id=fold_id,
    )


def panel(seed: int = SEED) -> tuple[dict[str, pd.Series], pd.PeriodIndex]:
    rows = pd.period_range("1990-01", periods=MONTHS, freq="M")
    rng = np.random.default_rng(seed)
    values = {node: rng.normal(0.0, 1.0, size=MONTHS) for node in NODES}
    series = {
        node: pd.Series(values[node], index=rows, name=node) for node in NODES
    }
    return series, rows


PANEL, ROWS = panel()


def record(
    *,
    candidates=FAMILY,
    raw_survivors=(),
    final_edges=(),
    fallback=False,
    fallback_edges=(),
    horizon: int = HORIZON,
    fold_id: int = FOLD_ID,
    floor: int = FLOOR,
    nodes=NODES,
) -> GraphRecord:
    """A hand-built record whose family, survivors and final graph are independent."""
    tested = tuple(candidates)
    return GraphRecord(
        floor=floor,
        fold_id=fold_id,
        horizon=horizon,
        reference="synthetic",
        row_count=MONTHS,
        node_set=tuple(nodes),
        candidates=tested,
        tested=tested,
        excluded=(),
        family_size=len(tested),
        p_raw={pair: 0.01 for pair in tested},
        q_bh={pair: 0.05 for pair in tested},
        raw_survivors=tuple(raw_survivors),
        n_by=len(raw_survivors),
        n_bh_F=len(raw_survivors),
        fallback=fallback,
        fallback_edges=tuple(fallback_edges),
        final_edges=tuple(final_edges),
        estimator="granger",
        lag_order=HORIZON,
        cpi_in_degree=0,
        isolated_nodes=(),
    )


def table_corr(table, seen=None):
    """A ``lead_lag_spearman``-shaped stub: ``(rho, p, n)`` looked up by pair."""

    def corr(cause: pd.Series, effect: pd.Series, rows: pd.PeriodIndex):
        pair = (cause.name, effect.name)
        if seen is not None:
            seen.append(pair)
        return table.get(pair, (float("nan"), float("nan"), 0))

    return corr


def bh_select(p, q=BH_Q):
    """The notebook's ``bh_select``, copied so the tests do not import notebook state."""
    values = np.asarray(p, dtype=float)
    if values.ndim != 1:
        raise ValueError("p must be one-dimensional")
    if np.isnan(values).any():
        raise ValueError("p contains NaN")
    m = values.size
    reject = np.zeros(m, dtype=bool)
    adjusted = np.ones(m, dtype=float)
    if m == 0:
        return reject, adjusted
    order = np.argsort(values)
    ranked = values[order]
    ranks = np.arange(1, m + 1, dtype=float)
    below = ranked <= (ranks / m) * q
    reject_sorted = np.zeros(m, dtype=bool)
    if below.any():
        reject_sorted[: int(np.max(np.nonzero(below)[0])) + 1] = True
    raw = ranked * m / ranks
    adjusted_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    reject[order] = reject_sorted
    adjusted[order] = adjusted_sorted
    return reject, adjusted


FALLBACK_EDGES = (("DELTA", "ALPHA"),)


def fallback_stub(z, fold_window, h, nodes, overlap_pairs):
    """D-028 shape: an ``arm="arm1"`` EdgeSet the module must retag."""
    edgeset = EdgeSet(
        fold=fold_window,
        edges=FALLBACK_EDGES,
        estimator="correlation",
        arm="arm1",
        lag_order=1,
        estimation_start=fold_window.train_start,
        estimation_end=last_label_eligible_origin(fold_window, h),
        horizon=h,
        statistic={FALLBACK_EDGES[0]: 0.42},
        excluded_pairs=frozenset(tuple(pair) for pair in overlap_pairs),
    )
    return edgeset, {"fallback": True}


def refusing_fallback(*_args):
    raise AssertionError("Arm 3 must not fall back when BH keeps a pair")


def build(source_record, table=None, *, corr=None, window=None, fdr=bh_select, fallback=fallback_stub):
    """Run ``arm3_graph`` on the fixture panel."""
    window = fold(source_record.fold_id) if window is None else window
    return arm3_graph(
        record=source_record,
        z=PANEL,
        fold=window,
        horizon=HORIZON,
        nodes=NODES,
        overlap_pairs=(),
        rows=ROWS,
        corr=table_corr(table or {}) if corr is None else corr,
        fdr=fdr,
        fallback=fallback,
    )


# Two pairs BH keeps at q=0.05 in a family of 12: p=0.001 and 0.002.
# The rest sit at p=0.9, which BH drops. Rho ranks the kept pair first at 0.9.
KEEP = {
    ("ALPHA", "BETA"): (0.9, 0.001, 100),
    ("BETA", "GAMMA"): (-0.7, 0.002, 100),
}
DROP = {pair: (0.5, 0.9, 100) for pair in FAMILY if pair not in KEEP}
TABLE = {**DROP, **KEEP}


class FamilyTests(unittest.TestCase):
    def test_the_family_is_the_record_candidates(self) -> None:
        seen = []
        source = record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:6])
        build(source, corr=table_corr({}, seen))
        self.assertEqual(seen, list(source.candidates))
        self.assertEqual(len(seen), len(set(seen)))


class SelectionTests(unittest.TestCase):
    def test_bh_keeps_the_planted_small_p_values(self) -> None:
        graph = build(record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:6]), TABLE)
        self.assertEqual(graph.edgeset.edges, (("ALPHA", "BETA"), ("BETA", "GAMMA")))
        self.assertEqual(graph.report["n_arm1_survivors"], 3)
        self.assertIs(graph.report["fallback"], False)
        self.assertEqual(graph.report["n_edges"], 2)
        self.assertNotIn("k_matched", graph.report)

    def test_k_does_not_select_edges(self) -> None:
        one = build(record(raw_survivors=FAMILY[:1], final_edges=FAMILY[:1]), TABLE)
        five = build(record(raw_survivors=FAMILY[:5], final_edges=FAMILY[:6]), TABLE)
        self.assertEqual(one.edgeset.edges, five.edgeset.edges)
        self.assertEqual(one.report["n_arm1_survivors"], 1)
        self.assertEqual(five.report["n_arm1_survivors"], 5)

    def test_empty_after_bh_uses_this_z_fallback_tagged_arm3(self) -> None:
        table = {pair: (0.4, 0.9, 100) for pair in FAMILY}
        source = record(
            raw_survivors=(),
            fallback=True,
            fallback_edges=FAMILY[:2],
            final_edges=FAMILY[:2],
        )
        graph = build(source, table)
        self.assertEqual(graph.edgeset.edges, FALLBACK_EDGES)
        self.assertEqual(graph.edgeset.arm, "arm3")
        self.assertIs(graph.report["fallback"], True)
        self.assertEqual(graph.report["n_arm1_survivors"], 0)
        self.assertNotEqual(graph.edgeset.edges, source.final_edges)

    def test_arm1_fallback_graph_is_not_returned(self) -> None:
        table = {pair: (0.4, 0.9, 100) for pair in FAMILY}
        source = record(raw_survivors=FAMILY[:2], final_edges=FAMILY[:2])
        graph = build(source, table)
        self.assertIs(graph.report["fallback"], True)
        self.assertEqual(graph.edgeset.arm, "arm3")
        self.assertEqual(graph.edgeset.edges, FALLBACK_EDGES)

    def test_bh_is_invariant_to_the_family_order(self) -> None:
        source = record(raw_survivors=FAMILY[:2], final_edges=FAMILY[:4])
        baseline = build(source, TABLE)
        shuffled = tuple(reversed(FAMILY))
        self.assertNotEqual(shuffled, FAMILY)
        other = build(record(candidates=shuffled, raw_survivors=FAMILY[:2],
                             final_edges=FAMILY[:4]), TABLE)
        self.assertEqual(other.edgeset.edges, baseline.edgeset.edges)
        self.assertEqual(other.report["graph_digest"], baseline.report["graph_digest"])


class RankingTests(unittest.TestCase):
    def test_ties_break_alphabetically(self) -> None:
        scores = {
            ("BETA", "GAMMA"): 0.8,
            ("ALPHA", "BETA"): -0.8,
            ("ALPHA", "GAMMA"): 0.8,
            ("BETA", "ALPHA"): 0.9,
        }
        ranked = top_k_edges(scores, 3)
        self.assertEqual(
            ranked.edges,
            (("BETA", "ALPHA"), ("ALPHA", "BETA"), ("ALPHA", "GAMMA")),
        )
        self.assertEqual(ranked.threshold, 0.8)
        self.assertEqual(ranked.ties_at_threshold, 3)
        self.assertFalse(ranked.short)

    def test_a_short_k_keeps_everything_and_sets_short(self) -> None:
        scores = {("ALPHA", "BETA"): 0.6, ("BETA", "GAMMA"): -0.2}
        ranked = top_k_edges(scores, 5)
        self.assertEqual(ranked.edges, (("ALPHA", "BETA"), ("BETA", "GAMMA")))
        self.assertEqual(ranked.threshold, 0.2)
        self.assertEqual(ranked.ties_at_threshold, 1)
        self.assertTrue(ranked.short)
        self.assertFalse(ranked.fallback_shared)
        self.assertEqual(ranked.n_scored_pairs, 2)

    def test_non_finite_p_values_never_reach_bh(self) -> None:
        table = dict(TABLE)
        table[("GAMMA", "ALPHA")] = (float("nan"), float("nan"), 12)
        scores = spearman_scores(FAMILY, PANEL, ROWS, table_corr(table))
        self.assertEqual(set(scores), set(FAMILY))
        self.assertFalse(math.isfinite(scores[("GAMMA", "ALPHA")][1]))
        graph = build(record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:6]), table)
        self.assertNotIn(("GAMMA", "ALPHA"), graph.edgeset.edges)
        self.assertNotIn(("GAMMA", "ALPHA"), graph.edgeset.statistic)
        self.assertEqual(graph.report["n_scored_pairs"], len(FAMILY) - 1)


class EdgeSetTests(unittest.TestCase):
    def test_the_edge_set_and_edge_index_round_trip(self) -> None:
        graph = build(record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:6]), TABLE)
        edgeset = graph.edgeset
        index = graph.edge_index
        self.assertEqual(edgeset.estimator, "correlation")
        self.assertEqual(edgeset.arm, "arm3")
        self.assertEqual(edgeset.lag_order, SPEARMAN_LAG)
        self.assertEqual(edgeset.lag_order, 1)
        self.assertEqual(index.key, EdgeKey("arm3", HORIZON, FOLD_ID, len(NODES)))
        self.assertEqual(index.node_ids, NODES)
        self.assertEqual(index.edge_type.tolist(), [0, 0])
        rows = [tuple(column) for column in zip(*index.edge_index.tolist())]
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(
            rows,
            [(NODES.index(source), NODES.index(target)) for source, target in edgeset.edges],
        )
        self.assertEqual(set(edgeset.statistic), set(edgeset.edges))
        self.assertEqual(edgeset.edges, (("ALPHA", "BETA"), ("BETA", "GAMMA")))
        for pair in edgeset.edges:
            rho, p_value, _n = TABLE[pair]
            self.assertEqual(edgeset.statistic[pair], rho)
            self.assertEqual(edgeset.p_value[pair], p_value)

    def test_the_digest_matches_digest_of_graph(self) -> None:
        graph = build(record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:6]), TABLE)
        expected = digest_of_graph(
            graph.edge_index.edge_index, graph.edge_index.edge_type, NODES
        )
        self.assertEqual(graph.report["graph_digest"], expected)
        self.assertEqual(len(graph.report["graph_digest"]), 64)
        self.assertEqual(graph.report["schema"], REPORT_SCHEMA)
        self.assertEqual(graph.report["arm"], "arm3")
        self.assertEqual(graph.report["n_edges"], len(graph.edgeset.edges))
        self.assertIs(graph.report["fallback"], False)

    def test_bh_survivors_do_not_call_fallback(self) -> None:
        build(
            record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:6]),
            TABLE,
            fallback=refusing_fallback,
        )


class ContractTests(unittest.TestCase):
    def test_a_record_for_another_key_is_refused(self) -> None:
        survivors = FAMILY[:2]
        with self.subTest("horizon"):
            other_horizon = record(raw_survivors=survivors, final_edges=FAMILY[:4],
                                   horizon=12)
            with self.assertRaises(ContractViolation):
                build(other_horizon, TABLE)
        with self.subTest("fold"):
            other_fold = record(raw_survivors=survivors, final_edges=FAMILY[:4], fold_id=7)
            with self.assertRaises(ContractViolation):
                build(other_fold, TABLE, window=fold(FOLD_ID))

    def test_a_record_whose_fallback_flag_disagrees_with_its_survivors_is_refused(self) -> None:
        with self.subTest("survivors but flagged fallback"):
            flagged = record(raw_survivors=FAMILY[:3], final_edges=FAMILY[:2],
                             fallback=True, fallback_edges=FAMILY[:2])
            with self.assertRaises(ContractViolation):
                build(flagged, TABLE)
        with self.subTest("no survivors but not flagged"):
            unmarked = record(raw_survivors=(), final_edges=(), fallback=False)
            with self.assertRaises(ContractViolation):
                build(unmarked, TABLE)


class ConstantTests(unittest.TestCase):
    def test_min_observations_matches_the_fallback_constant(self) -> None:
        self.assertEqual(MIN_OBSERVATIONS, graph_module.FALLBACK_MIN_OBSERVATIONS)
        self.assertEqual(MIN_OBSERVATIONS, 30)
        self.assertEqual(BH_Q, REGISTRY_BH_Q)
        self.assertEqual(BH_Q, 0.05)

    def test_spearman_scores_keeps_the_family_order_and_the_p_value(self) -> None:
        seen = []
        scores = spearman_scores(FAMILY, PANEL, ROWS, table_corr({}, seen))
        self.assertEqual(seen, list(FAMILY))
        self.assertEqual(tuple(scores), FAMILY)
        self.assertTrue(all(not math.isfinite(rho) for rho, _p, _n in scores.values()))
        self.assertTrue(all(not math.isfinite(p_value) for _rho, p_value, _n in scores.values()))

    def test_a_non_finite_rho_stays_in_the_ledger_but_is_never_ranked(self) -> None:
        table = {("ALPHA", "BETA"): (float("nan"), float("nan"), 40)}
        table[("BETA", "ALPHA")] = (0.25, 0.02, 40)
        pairs = (("ALPHA", "BETA"), ("BETA", "ALPHA"))
        scores = spearman_scores(pairs, PANEL, ROWS, table_corr(table))
        self.assertEqual(tuple(scores), pairs)
        self.assertFalse(math.isfinite(scores[("ALPHA", "BETA")][0]))
        ranked = top_k_edges(scores, 2)
        self.assertEqual(ranked.edges, (("BETA", "ALPHA"),))
        self.assertEqual(ranked.n_scored_pairs, 1)
        self.assertTrue(ranked.short)


if __name__ == "__main__":
    unittest.main(verbosity=2)
