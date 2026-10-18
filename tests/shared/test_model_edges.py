"""Task 4.1.3: EdgeSet to edge_index, keyed by arm x horizon x fold x N."""
import unittest

import pandas as pd
import torch

from abacus_core.experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from abacus_core.model.edges import (
    RELATION_MACRO_TO_CORPORATE, RELATION_MACRO_TO_MACRO, EdgeKey, build_edge_index,
)
from abacus_core.timing import FoldWindow

NODES = ("cpi", "oil", "rate", "jobs")
HORIZON = 6


def fold(fold_id: int = 3) -> FoldWindow:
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


def edgeset(edges, estimator: str = "granger") -> EdgeSet:
    window = fold()
    return EdgeSet(
        fold=window, edges=edges, estimator=estimator, arm="arm1", lag_order=6,
        estimation_start=window.train_start,
        estimation_end=last_label_eligible_origin(window, HORIZON), horizon=HORIZON,
    )


class BuildEdgeIndexTests(unittest.TestCase):
    def test_layout_is_source_row_then_target_row(self):
        built = build_edge_index(edgeset([("oil", "cpi"), ("rate", "jobs")]), NODES)
        self.assertEqual(built.edge_index.tolist(), [[1, 2], [0, 3]])
        self.assertEqual(built.edge_index.dtype, torch.int64)
        self.assertEqual(built.edge_type.tolist(), [RELATION_MACRO_TO_MACRO] * 2)
        self.assertEqual(built.edge_weight.tolist(), [1.0, 1.0])

    def test_dtypes_node_order_and_relation(self):
        built = build_edge_index(
            edgeset([("oil", "cpi")]), list(NODES), relation=RELATION_MACRO_TO_CORPORATE,
        )
        self.assertEqual(built.edge_type.dtype, torch.int64)
        self.assertEqual(built.edge_weight.dtype, torch.float32)
        self.assertEqual(built.edge_type.tolist(), [RELATION_MACRO_TO_CORPORATE])
        self.assertEqual(built.node_ids, NODES)
        self.assertIsInstance(built.node_ids, tuple)

    def test_one_source_may_have_several_targets(self):
        built = build_edge_index(edgeset([("oil", "rate"), ("oil", "cpi")]), NODES)
        self.assertEqual(built.edge_index.tolist(), [[1, 1], [0, 2]])

    def test_key_is_arm_horizon_fold_and_node_count(self):
        built = build_edge_index(edgeset([("oil", "cpi")]), NODES)
        self.assertEqual(built.key, EdgeKey("arm1", HORIZON, 3, 4))

    def test_edge_order_does_not_change_the_tensors(self):
        edges = [("rate", "jobs"), ("oil", "cpi"), ("jobs", "cpi")]
        a = build_edge_index(edgeset(edges), NODES)
        b = build_edge_index(edgeset(list(reversed(edges))), NODES)
        self.assertTrue(torch.equal(a.edge_index, b.edge_index))
        self.assertEqual(a.edge_index.tolist(), [[1, 2, 3], [0, 3, 0]])

    def test_weights_follow_their_edges_through_the_sort(self):
        """The larger weight belongs to the edge that sorts first, so a sort by weight would show."""
        weights = {("rate", "jobs"): 0.5, ("oil", "cpi"): 9.0}
        built = build_edge_index(edgeset([("rate", "jobs"), ("oil", "cpi")]), NODES, weights=weights)
        self.assertEqual(built.edge_index.tolist(), [[1, 2], [0, 3]])
        self.assertEqual(built.edge_weight.tolist(), [9.0, 0.5])

    def test_weights_must_be_finite_and_non_negative_as_float32(self):
        for bad in (float("inf"), float("nan"), -0.1, 1e40):
            with self.subTest(weight=bad), self.assertRaises(ContractViolation):
                build_edge_index(edgeset([("oil", "cpi")]), NODES, weights={("oil", "cpi"): bad})
        built = build_edge_index(edgeset([("oil", "cpi")]), NODES, weights={("oil", "cpi"): 0.0})
        self.assertEqual(built.edge_weight.tolist(), [0.0])

    def test_empty_graph_keeps_the_two_row_shape(self):
        built = build_edge_index(edgeset([], estimator="none"), NODES)
        self.assertEqual(tuple(built.edge_index.shape), (2, 0))
        self.assertEqual(tuple(built.edge_type.shape), (0,))
        self.assertEqual(tuple(built.edge_weight.shape), (0,))

    def test_edges_touching_an_absent_node_are_dropped(self):
        edges = [("oil", "cpi"), ("rate", "jobs")]
        absent_source = build_edge_index(edgeset(edges), NODES, present=[True, True, False, True])
        self.assertEqual(absent_source.edge_index.tolist(), [[1], [0]])
        absent_target = build_edge_index(edgeset(edges), NODES, present=[False, True, True, True])
        self.assertEqual(absent_target.edge_index.tolist(), [[2], [3]])

    def test_rejects_what_cannot_be_indexed(self):
        with self.assertRaises(ContractViolation):
            build_edge_index(edgeset([("oil", "gold")]), NODES)
        with self.assertRaises(ContractViolation):
            build_edge_index(edgeset([("oil", "cpi"), ("oil", "cpi")]), NODES)
        with self.assertRaises(ContractViolation):
            build_edge_index(edgeset([("oil", "cpi")]), ("cpi", "oil", "oil"))
        with self.assertRaises(ContractViolation):
            build_edge_index(edgeset([("oil", "cpi")]), NODES, present=[True])
        with self.assertRaises(ContractViolation):
            build_edge_index(edgeset([("oil", "cpi")]), NODES, weights={})
        with self.assertRaises(ContractViolation):
            build_edge_index(edgeset([("gold", "cpi")]), NODES)          # unknown source

    def test_an_edgeset_without_a_horizon_cannot_be_keyed(self):
        window = fold()
        unkeyed = EdgeSet(
            fold=window, edges=[("oil", "cpi")], estimator="none", arm="arm5", lag_order=0,
            estimation_start=window.train_start, estimation_end=window.train_end,
        )
        with self.assertRaises(ContractViolation):
            build_edge_index(unkeyed, NODES)


if __name__ == "__main__":
    unittest.main()
