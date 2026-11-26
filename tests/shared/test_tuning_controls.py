"""Tasks 6a.2.3 / 6b.2.4: Arm 4's degree-preserving rewire and Arm 1 preflight."""
import itertools
import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from statistics import mean
from unittest import mock

import pandas as pd
import torch

from abacus_core.experiment_contracts import (
    ContractViolation,
    EdgeSet,
    ExperimentRun,
    last_label_eligible_origin,
)
from abacus_core.model.artefacts import write_fit
from abacus_core.model.edges import RELATION_MACRO_TO_MACRO, EdgeIndex, EdgeKey, build_edge_index
from abacus_core.model.run_specs import RunSpec
from abacus_core.model.walkforward import FitResult
from abacus_core.seeding import SeedRecord
from abacus_core.timing import FoldWindow
from abacus_core.tuning.controls import (
    ARM1_DIGEST_SCHEMA,
    ATTEMPTS_PER_EDGE,
    CHOSEN_ATTEMPT_BUDGET,
    LOW_CHANGE_THRESHOLD,
    MIN_ATTEMPTS,
    REWIRE_NAMESPACE,
    REWIRE_REPORT_SCHEMA,
    RewireKey,
    check_arm1_source_graphs,
    control_graph,
    default_attempt_budget,
    digest_of_graph,
    empty_graph,
    read_arm1_digest,
    rewire_edges,
    rewire_seed,
    source_edgeset,
    worker_device_class,
    write_arm1_digest,
    write_rewire_report,
)

NODES = ("cpi", "oil", "rate", "jobs")
HORIZON = 6
FOLD_ID = 3
FLOOR = 30
BASE_EDGES = (("oil", "rate"), ("rate", "cpi"), ("jobs", "cpi"), ("cpi", "jobs"))

#: ``write_fit`` fsyncs each fit directory; Windows refuses to open a directory
#: for reading, so the host shim below drops that one durability call.  The
#: write/read and digest logic under test is unchanged.
_FSYNC_PATCH = None


def setUpModule():
    global _FSYNC_PATCH
    if os.name == "nt":
        _FSYNC_PATCH = mock.patch(
            "abacus_core.model.artefacts._fsync_dir", lambda path: None,
        )
        _FSYNC_PATCH.start()


def tearDownModule():
    if _FSYNC_PATCH is not None:
        _FSYNC_PATCH.stop()

def full_family(nodes=NODES):
    """Every ordered pair over ``nodes``: the widest admissible family."""
    return tuple(
        (source, target) for source in nodes for target in nodes if source != target
    )


#: Every ordered macro pair: the widest admissible family a test needs.
FULL_FAMILY = full_family()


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


def edgeset(
    edges=BASE_EDGES, *, horizon: int | None = HORIZON, fold_id: int = FOLD_ID,
    statistic=None, p_value=None,
) -> EdgeSet:
    window = fold(fold_id)
    return EdgeSet(
        fold=window,
        edges=edges,
        estimator="granger" if horizon is not None else "none",
        arm="arm1",
        lag_order=6 if horizon is not None else 0,
        estimation_start=window.train_start,
        estimation_end=(
            last_label_eligible_origin(window, horizon)
            if horizon is not None else window.train_end
        ),
        horizon=horizon,
        statistic=statistic or {},
        p_value=p_value or {},
    )


def rewire(
    edges=BASE_EDGES, *, nodes=NODES, family=FULL_FAMILY, source: EdgeSet | None = None,
    **kwargs,
):
    return rewire_edges(
        source if source is not None else edgeset(edges),
        nodes,
        family,
        floor=kwargs.pop("floor", FLOOR),
        **kwargs,
    )


def degrees(edges, nodes):
    out = {node: 0 for node in nodes}
    incoming = {node: 0 for node in nodes}
    for source, target in edges:
        out[source] += 1
        incoming[target] += 1
    return out, incoming


# ---- Arm 1 digest / preflight fixtures --------------------------------------

FREEZE = "c" * 64
OTHER_FREEZE = "e" * 64
COMMIT = "a" * 40
PREREG = ExperimentRun.FROZEN_PREREG_HASH or "b" * 64
CPU = {"device": "cpu", "torch": "2.8.0"}
OTHER_CPU = {"device": "cpu", "torch": "2.9.0"}
ALT_EDGES = (("oil", "cpi"), ("cpi", "rate"), ("rate", "jobs"), ("jobs", "oil"))
FALLBACK = (("cpi", "oil"), ("oil", "rate"), ("rate", "jobs"), ("jobs", "cpi"))
STAR = (("cpi", "oil"), ("cpi", "rate"), ("cpi", "jobs"))


def window_for(horizon: int, fold_id: int) -> FoldWindow:
    months = tuple(pd.date_range("1990-01-31", periods=140, freq="ME"))
    return FoldWindow(
        train_positions=tuple(range(0, 109)),
        validation_positions=(),
        test_positions=tuple(range(120, 132)),
        purge_positions=tuple(range(109, 109 + horizon)),
        embargo_positions=tuple(range(109 + horizon, 114 + horizon)),
        month_ends=months,
        policy_identity="a" * 64,
        fold_id=fold_id,
    )


def tensors_for(edges, nodes=NODES):
    position = {node: index for index, node in enumerate(nodes)}
    pairs = sorted((position[source], position[target]) for source, target in edges)
    index = torch.tensor(
        [[source for source, _ in pairs], [target for _, target in pairs]], dtype=torch.int64,
    ).reshape(2, len(pairs))
    return index, torch.zeros(len(pairs), dtype=torch.int64)


def run_spec(case="cpi_only", *, seed=0, horizon=HORIZON, fold_id=FOLD_ID, floor=FLOOR):
    return RunSpec(
        case=case, arm="arm1", horizon=horizon, fold_id=fold_id, seed=seed,
        lam=0.0 if case == "cpi_only" else 0.2, df_floor=floor,
    )


def specs_for(cases=("cpi_only",), *, horizon=HORIZON, fold_id=FOLD_ID,
              seeds=(0, 1, 2, 3, 4), floor=FLOOR):
    return tuple(
        run_spec(case, seed=seed, horizon=horizon, fold_id=fold_id, floor=floor)
        for case in cases for seed in seeds
    )


def fit_result(spec, edges=BASE_EDGES, nodes=NODES, device_class=None):
    classes = CPU if device_class is None else device_class
    index, types = tensors_for(edges, nodes)
    return FitResult(
        spec=spec,
        forecasts=(),
        losses=(),
        h0=torch.zeros((1, len(nodes), 1)),
        attention=(),
        embeddings=(),
        edge_index=index,
        edge_type=types,
        node_ids=tuple(nodes),
        inputs_digest="d" * 64,
        seed_record=SeedRecord(
            seed=spec.seed, python_hash_seed=None, python_version="3.12.11",
            numpy_version="2.3.3",
        ),
        wall_seconds=0.0,
        device="cpu",
        device_class=classes,
    )


def write_root(root, specs, *, edges=BASE_EDGES, nodes=NODES, device_class=None, freeze=FREEZE):
    classes = CPU if device_class is None else device_class
    for spec in specs:
        write_fit(
            fit_result(spec, edges=edges, nodes=nodes, device_class=classes),
            root,
            code_commit=COMMIT,
            prereg_hash=PREREG,
            freeze_digest=freeze,
        )
    return Path(root)


class SeedTests(unittest.TestCase):
    def test_seed_is_stable_for_the_key(self):
        """A golden value: the seed cannot drift silently under the same name."""
        self.assertEqual(
            rewire_seed(RewireKey(HORIZON, FOLD_ID, FLOOR)), 14567474059950390900,
        )

    def test_seed_changes_with_every_key_component(self):
        base = rewire_seed(RewireKey(6, 3, 30))
        self.assertNotEqual(base, rewire_seed(RewireKey(12, 3, 30)))
        self.assertNotEqual(base, rewire_seed(RewireKey(6, 4, 30)))
        self.assertNotEqual(base, rewire_seed(RewireKey(6, 3, 15)))

    def test_seed_is_versioned_by_its_namespace(self):
        key = RewireKey(HORIZON, FOLD_ID, FLOOR)
        self.assertNotEqual(rewire_seed(key), rewire_seed(key, "abacus-arm4-rewire-v2"))
        with self.assertRaises(ContractViolation):
            rewire_seed(key, "")

    def test_seed_depends_on_the_key_not_the_graph(self):
        other = (("oil", "cpi"), ("rate", "jobs"), ("jobs", "rate"))
        self.assertEqual(
            rewire(BASE_EDGES).seed,
            rewire(other, family=tuple(other) + FULL_FAMILY).seed,
        )


class BudgetTests(unittest.TestCase):
    def test_default_budget_is_a_hundred_per_edge_with_a_thousand_floor(self):
        self.assertEqual(ATTEMPTS_PER_EDGE, 100)
        self.assertEqual(MIN_ATTEMPTS, 1_000)
        for n_edges, expected in ((0, 1_000), (1, 1_000), (10, 1_000), (11, 1_100), (40, 4_000)):
            with self.subTest(n_edges=n_edges):
                self.assertEqual(default_attempt_budget(n_edges), expected)

    def test_default_budget_is_used_and_reported(self):
        result = rewire()
        self.assertEqual(result.attempt_budget, default_attempt_budget(len(BASE_EDGES)))
        self.assertEqual(result.attempts, result.attempt_budget)
        self.assertLessEqual(result.accepted, result.attempts)

    def test_the_budget_is_an_explicit_non_adaptive_parameter(self):
        zero = rewire(attempt_budget=0)
        self.assertEqual((zero.attempt_budget, zero.attempts, zero.accepted), (0, 0, 0))
        seven = rewire(attempt_budget=7)
        self.assertEqual((seven.attempt_budget, seven.attempts), (7, 7))

    def test_invalid_budgets_are_rejected(self):
        for bad in (-1, True, 1.5):
            with self.subTest(budget=bad), self.assertRaises(ContractViolation):
                rewire(attempt_budget=bad)
        with self.assertRaises(ContractViolation):
            default_attempt_budget(-1)


class TopologyTests(unittest.TestCase):
    def test_degrees_edge_count_and_node_order_are_preserved(self):
        source = edgeset()
        result = rewire(source=source)
        self.assertEqual(result.node_ids, NODES)
        self.assertEqual(len(result.edges), len(source.edges))
        self.assertEqual(degrees(result.edges, NODES), degrees(source.edges, NODES))
        self.assertEqual(result.key, RewireKey(HORIZON, FOLD_ID, FLOOR))

    def test_changed_fraction_counts_source_edges_absent_from_the_rewired_graph(self):
        result = rewire()
        self.assertGreater(result.changed_edges, 0)
        source_set, rewired_set = set(result.source_edges), set(result.edges)
        self.assertEqual(result.changed_edges, len(source_set - rewired_set))
        self.assertEqual(result.changed_edges, len(rewired_set - source_set))
        self.assertAlmostEqual(
            result.changed_fraction, result.changed_edges / len(source_set),
        )
        self.assertFalse(result.unchanged)

    def test_the_rewire_is_invariant_to_input_edge_order(self):
        reference = rewire()
        for permutation in itertools.permutations(BASE_EDGES):
            with self.subTest(permutation=permutation):
                result = rewire(permutation)
                self.assertEqual(result.edges, reference.edges)
                self.assertEqual(result.seed, reference.seed)
                self.assertEqual(
                    (result.attempts, result.accepted, result.changed_edges),
                    (reference.attempts, reference.accepted, reference.changed_edges),
                )
                self.assertTrue(torch.equal(
                    result.edge_index.edge_index, reference.edge_index.edge_index,
                ))

    def test_tensors_are_canonical_binary_and_keyed_to_arm4(self):
        result = rewire()
        index = result.edge_index
        self.assertIsInstance(index, EdgeIndex)
        self.assertEqual(tuple(index.edge_index.shape), (2, len(result.edges)))
        self.assertEqual(index.edge_index.dtype, torch.int64)
        self.assertEqual(index.edge_type.tolist(), [RELATION_MACRO_TO_MACRO] * len(result.edges))
        self.assertEqual(index.edge_weight.tolist(), [1.0] * len(result.edges))
        self.assertEqual(index.node_ids, NODES)
        self.assertEqual((index.key.arm, index.key.horizon, index.key.fold_id), ("arm4", HORIZON, FOLD_ID))

        position = {node: i for i, node in enumerate(NODES)}
        expected = sorted(
            ([position[source], position[target]] for source, target in result.edges),
            key=lambda row: (row[0], row[1]),
        )
        self.assertEqual(
            [[row[0] for row in expected], [row[1] for row in expected]],
            index.edge_index.tolist(),
        )

    def test_rewired_edges_stay_inside_the_family_and_carry_no_old_q_values(self):
        source = edgeset(
            statistic={edge: 0.01 for edge in BASE_EDGES},
            p_value={edge: 0.02 for edge in BASE_EDGES},
        )
        result = rewire(source=source)
        self.assertLessEqual(set(result.edges), set(FULL_FAMILY))
        self.assertEqual(result.edge_set.statistic, {})
        self.assertEqual(result.edge_set.p_value, {})
        self.assertEqual(result.source_edges, tuple(sorted(
            BASE_EDGES, key=lambda pair: (NODES.index(pair[0]), NODES.index(pair[1])),
        )))
        self.assertEqual(source.estimator, "granger")
        self.assertEqual(source.arm, "arm1")

    def test_no_self_loops_or_duplicate_edges(self):
        result = rewire()
        self.assertEqual(len(set(result.edges)), len(result.edges))
        self.assertFalse([edge for edge in result.edges if edge[0] == edge[1]])

    def test_a_narrow_but_legal_family_still_changes_only_inside_it(self):
        result = rewire(nodes=("x1", "x2", "x3", "x4"), edges=(
            ("x1", "x2"), ("x2", "x3"), ("x3", "x4"), ("x4", "x1"),
        ), family=(
            ("x1", "x2"), ("x2", "x3"), ("x3", "x4"), ("x4", "x1"),
            ("x1", "x4"), ("x3", "x2"),
        ))
        self.assertLessEqual(set(result.edges), {
            ("x1", "x2"), ("x2", "x3"), ("x3", "x4"), ("x4", "x1"),
            ("x1", "x4"), ("x3", "x2"),
        })


class DegenerateTests(unittest.TestCase):
    def assert_degenerate(self, source, family=FULL_FAMILY, nodes=NODES):
        result = rewire(source=source, family=family, nodes=nodes)
        self.assertTrue(result.degenerate)
        self.assertEqual(result.edges, result.source_edges)
        self.assertEqual(result.changed_edges, 0)
        self.assertEqual(result.changed_fraction, 0.0)
        self.assertEqual((result.attempts, result.accepted), (0, 0))
        self.assertTrue(result.unchanged)
        self.assertEqual(result.edge_set.estimator, "rewired")
        self.assertEqual(result.edge_set.arm, "arm4")
        return result

    def test_star_all_edges_from_one_source(self):
        star = (("cpi", "oil"), ("cpi", "rate"), ("cpi", "jobs"))
        self.assert_degenerate(edgeset(star))

    def test_star_all_edges_into_one_target(self):
        sink = (("cpi", "jobs"), ("oil", "jobs"), ("rate", "jobs"))
        self.assert_degenerate(edgeset(sink))

    def test_reciprocal_pair_only_switches_into_self_loops(self):
        reciprocal = (("cpi", "oil"), ("oil", "cpi"))
        self.assert_degenerate(edgeset(reciprocal))

    def test_fallback_graph_where_every_node_has_in_degree_one(self):
        """A fallback keeps one in-neighbour per effect; its own pairs are the family."""
        fallback = (("cpi", "oil"), ("oil", "rate"), ("rate", "jobs"), ("jobs", "cpi"))
        self.assert_degenerate(edgeset(fallback), family=fallback)

    def test_all_in_degree_one_alone_is_not_the_cause(self):
        """The exact test is about legal switches, not a degree shape or edge count."""
        fallback = (("cpi", "oil"), ("oil", "rate"), ("rate", "jobs"), ("jobs", "cpi"))
        result = rewire(edges=fallback)
        self.assertFalse(result.degenerate)

    def test_narrow_family_that_forbids_the_only_new_pair(self):
        cycle = (("x1", "x2"), ("x2", "x3"), ("x3", "x4"), ("x4", "x1"))
        narrow = cycle + (("x3", "x2"),)
        self.assert_degenerate(
            edgeset(cycle), family=narrow, nodes=("x1", "x2", "x3", "x4"),
        )

    def test_empty_graph(self):
        self.assert_degenerate(edgeset(()), family=())

    def test_degeneracy_is_an_exact_check_not_a_failed_draw(self):
        star = (("cpi", "oil"), ("cpi", "rate"), ("cpi", "jobs"))
        source = edgeset(star)
        zero = rewire(source=source, attempt_budget=0)
        huge = rewire(source=source, attempt_budget=10_000)
        self.assertEqual(zero.degenerate, True)
        self.assertEqual(huge.degenerate, True)
        self.assertEqual((huge.attempts, huge.accepted), (0, 0))
        self.assertEqual(zero.edges, huge.edges)

    def test_legal_switches_exist_but_the_budget_accepts_none(self):
        result = rewire(attempt_budget=0)
        self.assertFalse(result.degenerate)
        self.assertEqual((result.attempts, result.accepted), (0, 0))
        self.assertEqual(result.changed_edges, 0)
        self.assertEqual(result.changed_fraction, 0.0)
        self.assertEqual(result.edges, result.source_edges)
        self.assertTrue(result.unchanged)
        self.assertGreater(rewire(attempt_budget=1_000).changed_edges, 0)


class LegalityTests(unittest.TestCase):
    def test_a_legal_switch_is_applied_exactly(self):
        edges = (("a", "b"), ("c", "d"))
        nodes = ("a", "b", "c", "d")
        result = rewire(
            edges=edges, nodes=nodes, family=full_family(nodes), attempt_budget=1,
        )
        self.assertFalse(result.degenerate)
        self.assertEqual((result.attempts, result.accepted), (1, 1))
        self.assertEqual(result.edges, (("a", "d"), ("c", "b")))
        self.assertEqual(result.changed_edges, 2)
        self.assertEqual(result.changed_fraction, 1.0)

    def test_shared_source_is_forbidden(self):
        edges = (("a", "b"), ("a", "d"))
        nodes = ("a", "b", "c", "d")
        result = rewire(edges=edges, nodes=nodes, family=full_family(nodes))
        self.assertTrue(result.degenerate)

    def test_shared_target_is_forbidden(self):
        edges = (("a", "b"), ("c", "b"))
        nodes = ("a", "b", "c", "d")
        result = rewire(edges=edges, nodes=nodes, family=full_family(nodes))
        self.assertTrue(result.degenerate)

    def test_a_three_cycle_is_degenerate(self):
        """Every pair of a 3-cycle shares an endpoint in the forbidden way."""
        nodes = ("a", "b", "c")
        result = rewire(
            edges=(("a", "b"), ("b", "c"), ("c", "a")),
            nodes=nodes,
            family=full_family(nodes),
        )
        self.assertTrue(result.degenerate)

    def test_source_self_loops_and_duplicates_are_rejected(self):
        nodes = ("a", "b", "c", "d")
        with self.assertRaises(ContractViolation):
            rewire(edges=(("a", "a"), ("c", "d")), nodes=nodes)
        with self.assertRaises(ContractViolation):
            rewire(edges=(("a", "b"), ("a", "b")), nodes=nodes)

    def test_source_edges_outside_the_family_are_rejected(self):
        with self.assertRaises(ContractViolation):
            rewire(family=(("oil", "rate"), ("rate", "cpi"), ("jobs", "cpi")))

    def test_edges_outside_the_node_order_are_rejected(self):
        with self.assertRaises(ContractViolation):
            rewire(edges=(("oil", "gold"),), family=(("oil", "gold"),))

    def test_duplicate_node_ids_are_rejected(self):
        with self.assertRaises(ContractViolation):
            rewire(nodes=("cpi", "oil", "rate", "jobs", "cpi"))


class EdgeSetTests(unittest.TestCase):
    def test_the_rewired_edgeset_fits_and_is_used(self):
        source = edgeset()
        result = rewire(source=source)
        rewired = result.edge_set
        self.assertIsInstance(rewired, EdgeSet)
        self.assertEqual((rewired.estimator, rewired.arm), ("rewired", "arm4"))
        self.assertEqual(tuple(rewired.edges), result.edges)
        self.assertEqual(rewired.horizon, source.horizon)
        self.assertIs(rewired.fold, source.fold)
        self.assertEqual(rewired.lag_order, source.lag_order)
        self.assertEqual(rewired.estimation_start, source.estimation_start)
        self.assertEqual(rewired.estimation_end, source.estimation_end)
        self.assertEqual(rewired.excluded_pairs, source.excluded_pairs)

    def test_an_unkeyed_source_is_rejected(self):
        with self.assertRaises(ContractViolation):
            rewire(source=edgeset((), horizon=None))

    def test_the_floor_must_be_an_approved_one(self):
        for bad in (7, 0, True, 30.0):
            with self.subTest(floor=bad), self.assertRaises(ContractViolation):
                rewire(floor=bad)

    def test_the_supplied_node_order_is_preserved(self):
        nodes = ("jobs", "rate", "oil", "cpi")
        result = rewire(nodes=nodes)
        self.assertEqual(result.node_ids, nodes)
        self.assertEqual(result.edge_index.node_ids, nodes)
        self.assertEqual(result.edge_index.key.n_nodes, len(nodes))

    def test_the_source_graph_is_not_mutated(self):
        source = edgeset()
        before = tuple(source.edges)
        rewire(source=source)
        self.assertEqual(tuple(source.edges), before)
        self.assertEqual(source.estimator, "granger")


class GraphDigestTests(unittest.TestCase):
    def test_same_graph_same_digest_across_representations(self):
        index, types = tensors_for(BASE_EDGES)
        expected = digest_of_graph(index, types, NODES)
        self.assertRegex(expected, r"^[0-9a-f]{64}$")
        self.assertEqual(expected, digest_of_graph(index.numpy(), types.numpy(), NODES))
        self.assertEqual(expected, digest_of_graph(index, types, list(NODES)))
        self.assertEqual(expected, digest_of_graph(index, types, NODES))

    def test_edge_order_does_not_change_the_digest(self):
        index, types = tensors_for(BASE_EDGES)
        self.assertEqual(
            digest_of_graph(index, types, NODES),
            digest_of_graph(torch.flip(index, dims=[1]), torch.flip(types, dims=[0]), NODES),
        )

    def test_a_different_graph_changes_the_digest(self):
        self.assertNotEqual(
            digest_of_graph(*tensors_for(BASE_EDGES), NODES),
            digest_of_graph(*tensors_for(ALT_EDGES), NODES),
        )

    def test_a_different_node_order_changes_the_digest(self):
        index, types = tensors_for(BASE_EDGES)
        self.assertNotEqual(
            digest_of_graph(index, types, NODES),
            digest_of_graph(index, types, tuple(reversed(NODES))),
        )

    def test_invalid_graphs_are_rejected(self):
        index, types = tensors_for(BASE_EDGES)
        with self.assertRaises(ValueError):
            digest_of_graph(
                torch.cat([index, index[:, :1]], dim=1),
                torch.cat([types, types[:1]]),
                NODES,
            )
        with self.assertRaises(ValueError):
            digest_of_graph(torch.tensor([[0], [9]]), torch.zeros(1, dtype=torch.int64), NODES)
        with self.assertRaises(ValueError):
            digest_of_graph(index.float(), types, NODES)
        with self.assertRaises(ValueError):
            digest_of_graph(index, types, ("cpi", "cpi", "rate", "jobs"))


class EmptyGraphTests(unittest.TestCase):
    def test_arm5_graph_is_the_canonical_empty_one(self):
        graph = empty_graph(NODES, HORIZON, FOLD_ID, FLOOR)
        self.assertEqual(graph.key, EdgeKey("arm5", HORIZON, FOLD_ID, len(NODES)))
        self.assertEqual(graph.node_ids, NODES)
        self.assertEqual(tuple(graph.edge_index.shape), (2, 0))
        self.assertEqual(tuple(graph.edge_type.shape), (0,))
        self.assertEqual(tuple(graph.edge_weight.shape), (0,))
        self.assertEqual(graph.edge_index.dtype, torch.int64)
        self.assertEqual(graph.edge_type.dtype, torch.int64)
        self.assertEqual(graph.edge_weight.dtype, torch.float32)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ContractViolation):
            empty_graph(("cpi", "cpi"), HORIZON, FOLD_ID, FLOOR)
        with self.assertRaises(ContractViolation):
            empty_graph(NODES, 0, FOLD_ID, FLOOR)
        with self.assertRaises(ContractViolation):
            empty_graph(NODES, HORIZON, -1, FLOOR)
        with self.assertRaises(ContractViolation):
            empty_graph(NODES, HORIZON, FOLD_ID, 7)


class DigestFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))
        self.out = self.root / "digest.json"
        self.folds = {(HORIZON, FOLD_ID): window_for(HORIZON, FOLD_ID)}

    def preflight(self, roots, specs, *, admissible=FULL_FAMILY, freeze=FREEZE, **kwargs):
        return write_arm1_digest(
            roots, self.out, specs=specs, folds=self.folds,
            freeze_digest=freeze, admissible=admissible, **kwargs,
        )

    def test_round_trip_records_one_three_part_key(self):
        specs = specs_for()
        run = write_root(self.root / "run", specs)
        report = self.preflight(run, specs)
        parsed = read_arm1_digest(self.out)
        index, types = tensors_for(BASE_EDGES)
        self.assertEqual(parsed.freeze_digest, FREEZE)
        self.assertEqual(parsed.device_class, CPU)
        self.assertEqual(set(parsed.graphs), {(HORIZON, FOLD_ID, FLOOR)})
        self.assertEqual(parsed.graphs[(HORIZON, FOLD_ID, FLOOR)],
                         digest_of_graph(index, types, NODES))
        self.assertEqual(report.total, 1)
        self.assertEqual(report.n_fits, len(specs))
        self.assertEqual(report.n_roots, 1)
        self.assertEqual(report.digest_path, self.out)
        self.assertEqual(report.keys[0].key, (HORIZON, FOLD_ID, FLOOR))
        self.assertEqual(json.loads(self.out.read_text(encoding="utf-8"))["graphs"].keys(),
                         {f"{HORIZON},{FOLD_ID},{FLOOR}"})

    def test_the_file_carries_no_forecasts_losses_or_outcomes(self):
        specs = specs_for()
        self.preflight(write_root(self.root / "run", specs), specs)
        document = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(
            set(document), {"schema", "freeze_digest", "device_class", "graphs"},
        )
        self.assertEqual(document["schema"], ARM1_DIGEST_SCHEMA)
        for forbidden in ("forecast", "loss", "outcome", "origin", "target"):
            self.assertNotIn(forbidden, self.out.read_text(encoding="utf-8"))

    def test_both_cases_agree_on_a_shared_key(self):
        specs = specs_for(("cpi_only", "forecast_all"))
        report = self.preflight(write_root(self.root / "run", specs), specs)
        self.assertEqual(report.n_fits, 2 * 5)
        self.assertEqual(report.total, 1)
        self.assertEqual(read_arm1_digest(self.out).graphs[(HORIZON, FOLD_ID, FLOOR)],
                         report.keys[0].digest)

    def test_the_two_cases_may_select_different_floors_at_one_horizon_and_fold(self):
        specs = specs_for(("cpi_only",), floor=15) + specs_for(("forecast_all",), floor=30)
        run = write_root(self.root / "run", specs)
        report = self.preflight(run, specs)
        self.assertEqual({key.key for key in report.keys},
                         {(HORIZON, FOLD_ID, 15), (HORIZON, FOLD_ID, 30)})
        self.assertEqual(set(read_arm1_digest(self.out).graphs),
                         {(HORIZON, FOLD_ID, 15), (HORIZON, FOLD_ID, 30)})

    def test_a_missing_seed_is_rejected(self):
        specs = specs_for()
        run = write_root(self.root / "run", specs[:-1])
        with self.assertRaises(ValueError) as caught:
            self.preflight(run, specs)
        self.assertIn("lack expected fits", str(caught.exception))

    def test_an_inconsistent_graph_across_seeds_is_rejected(self):
        specs = specs_for()
        run = self.root / "run"
        for spec in specs:
            write_fit(
                fit_result(spec, edges=BASE_EDGES if spec.seed != 4 else ALT_EDGES), run,
                code_commit=COMMIT, prereg_hash=PREREG, freeze_digest=FREEZE,
            )
        with self.assertRaises(ValueError) as caught:
            self.preflight(run, specs)
        self.assertIn("disagree on the graph", str(caught.exception))

    def test_an_inconsistent_node_order_across_seeds_is_rejected(self):
        specs = specs_for()
        run = self.root / "run"
        for spec in specs:
            nodes = NODES if spec.seed != 4 else ("oil", "cpi", "rate", "jobs")
            write_fit(
                fit_result(spec, nodes=nodes), run,
                code_commit=COMMIT, prereg_hash=PREREG, freeze_digest=FREEZE,
            )
        with self.assertRaises(ValueError) as caught:
            self.preflight(run, specs)
        self.assertIn("node order", str(caught.exception))

    def test_overlapping_roots_are_rejected(self):
        specs = specs_for()
        run = write_root(self.root / "run", specs)
        with self.assertRaises(ValueError) as caught:
            self.preflight([run, run], specs)
        self.assertIn("overlapping", str(caught.exception))

    def test_a_fit_outside_the_spec_matrix_is_rejected(self):
        specs = specs_for()
        run = write_root(self.root / "run", specs + specs_for(fold_id=FOLD_ID + 1))
        with self.assertRaises(ValueError) as caught:
            self.preflight(run, specs)
        self.assertIn("outside the spec matrix", str(caught.exception))

    def test_a_wrong_freeze_is_rejected(self):
        specs = specs_for()
        run = write_root(self.root / "run", specs)
        with self.assertRaises(ValueError) as caught:
            self.preflight(run, specs, freeze=OTHER_FREEZE)
        self.assertIn("freeze", str(caught.exception))

    def test_a_mixed_device_class_is_rejected(self):
        specs = specs_for()
        first = write_root(self.root / "first", specs[:3])
        second = write_root(self.root / "second", specs[3:], device_class=OTHER_CPU)
        with self.assertRaises(ValueError) as caught:
            self.preflight([first, second], specs)
        self.assertIn("device class", str(caught.exception))

    def test_the_two_cases_disagreeing_on_a_shared_key_is_rejected(self):
        specs = specs_for(("cpi_only", "forecast_all"))
        run = self.root / "run"
        for spec in specs:
            edges = BASE_EDGES if spec.case == "cpi_only" else ALT_EDGES
            write_fit(
                fit_result(spec, edges=edges), run,
                code_commit=COMMIT, prereg_hash=PREREG, freeze_digest=FREEZE,
            )
        with self.assertRaises(ValueError) as caught:
            self.preflight(run, specs)
        self.assertIn("disagree on the graph", str(caught.exception))

    def test_a_missing_file_raises_os_error(self):
        with self.assertRaises(OSError):
            read_arm1_digest(self.root / "absent.json")

    def test_malformed_files_are_rejected(self):
        cases = ("not json", "[]", json.dumps({"schema": "other"}))
        for position, content in enumerate(cases):
            path = self.root / f"bad{position}.json"
            path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaises(ValueError):
                read_arm1_digest(path)

    def test_a_digest_file_with_a_two_part_key_is_rejected(self):
        specs = specs_for()
        self.preflight(write_root(self.root / "run", specs), specs)
        document = json.loads(self.out.read_text(encoding="utf-8"))
        document["graphs"] = {f"{HORIZON},{FOLD_ID}": next(iter(document["graphs"].values()))}
        self.out.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(ValueError):
            read_arm1_digest(self.out)


class CheckSourceGraphsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))
        self.specs = specs_for()
        self.run = write_root(self.root / "run", self.specs)
        self.report = write_arm1_digest(
            self.run, self.root / "digest.json", specs=self.specs,
            folds={(HORIZON, FOLD_ID): window_for(HORIZON, FOLD_ID)},
            freeze_digest=FREEZE, admissible=FULL_FAMILY,
        )
        self.digest = read_arm1_digest(self.report.digest_path)
        self.key = (HORIZON, FOLD_ID, FLOOR)

    def rebuilt(self, *, edges=BASE_EDGES, nodes=NODES):
        index, types = tensors_for(edges, nodes)
        return {self.key: (index, types, tuple(nodes))}

    def test_matching_graphs_pass(self):
        check_arm1_source_graphs(self.rebuilt(), self.digest)
        check_arm1_source_graphs(self.rebuilt(), self.digest, freeze_digest=FREEZE)
        check_arm1_source_graphs(
            self.rebuilt(), self.digest, control_device_class=CPU,
        )

    def test_an_unexpected_rebuilt_key_stops_the_run(self):
        rebuilt = self.rebuilt()
        rebuilt[(HORIZON, FOLD_ID, 15)] = rebuilt[self.key]
        with self.assertRaises(ValueError) as caught:
            check_arm1_source_graphs(rebuilt, self.digest)
        self.assertIn("unexpected", str(caught.exception))

    def test_a_wrong_control_device_class_stops_the_run(self):
        with self.assertRaises(ValueError) as caught:
            check_arm1_source_graphs(
                self.rebuilt(), self.digest, control_device_class=OTHER_CPU,
            )
        self.assertIn("device class", str(caught.exception))

    def test_a_changed_edge_stops_the_run(self):
        with self.assertRaises(ValueError) as caught:
            check_arm1_source_graphs(self.rebuilt(edges=ALT_EDGES), self.digest)
        self.assertIn("mismatched", str(caught.exception))

    def test_a_missing_key_stops_the_run(self):
        with self.assertRaises(ValueError) as caught:
            check_arm1_source_graphs({}, self.digest)
        self.assertIn("missing", str(caught.exception))

    def test_a_wrong_node_order_stops_the_run(self):
        nodes = ("oil", "cpi", "rate", "jobs")
        with self.assertRaises(ValueError):
            check_arm1_source_graphs(self.rebuilt(nodes=nodes), self.digest)

    def test_a_wrong_freeze_stops_the_run(self):
        with self.assertRaises(ValueError) as caught:
            check_arm1_source_graphs(self.rebuilt(), self.digest, freeze_digest=OTHER_FREEZE)
        self.assertIn("freeze", str(caught.exception))

    def test_an_unreadable_digest_stops_the_run(self):
        with self.assertRaises(OSError):
            read_arm1_digest(self.root / "absent.json")


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))

    def preflight(self, name, specs, *, edges, nodes=NODES, admissible=FULL_FAMILY,
                  folds=None, **kwargs):
        run = write_root(self.root / name, specs, edges=edges, nodes=nodes)
        return write_arm1_digest(
            run, self.root / f"{name}-digest.json", specs=specs,
            folds=folds or {(HORIZON, FOLD_ID): window_for(HORIZON, FOLD_ID)},
            freeze_digest=FREEZE, admissible=admissible, **kwargs,
        )

    def test_a_star_is_degenerate_on_every_key(self):
        specs = specs_for(fold_id=3) + specs_for(fold_id=4)
        folds = {(HORIZON, 3): window_for(HORIZON, 3), (HORIZON, 4): window_for(HORIZON, 4)}
        report = self.preflight("star", specs, edges=STAR, folds=folds)
        self.assertEqual(report.total, 2)
        self.assertEqual(report.degenerate_count, 2)
        self.assertEqual(report.low_change_count, 2)
        for key in report.keys:
            with self.subTest(key=key.key):
                self.assertTrue(key.degenerate)
                self.assertTrue(key.low_change)
                self.assertEqual((key.attempts, key.accepted, key.changed_edges), (0, 0, 0))
                self.assertEqual(key.changed_fraction, 0.0)
                self.assertEqual(key.source_edges, len(STAR))

    def test_a_fallback_with_its_own_family_is_degenerate(self):
        specs = specs_for()
        report = self.preflight("fallback", specs, edges=FALLBACK, admissible=FALLBACK)
        self.assertEqual(report.degenerate_count, 1)
        self.assertTrue(report.keys[0].low_change)

    def test_a_narrow_family_is_degenerate(self):
        family = FALLBACK + (("cpi", "jobs"),)
        specs = specs_for()
        report = self.preflight("narrow", specs, edges=FALLBACK, admissible=family)
        self.assertEqual(report.degenerate_count, 1)
        self.assertEqual(report.keys[0].changed_edges, 0)

    def test_a_switchable_matching_is_not_degenerate(self):
        nodes = ("a", "b", "c", "d")
        edges = (("a", "b"), ("c", "d"))
        specs = specs_for()
        report = self.preflight(
            "matching", specs, edges=edges, nodes=nodes,
            admissible=full_family(nodes), attempt_budget=1,
        )
        key = report.keys[0]
        self.assertFalse(key.degenerate)
        self.assertFalse(key.low_change)
        self.assertEqual((key.attempts, key.accepted), (1, 1))
        self.assertEqual(key.changed_edges, 2)
        self.assertEqual(key.changed_fraction, 1.0)

    def test_low_change_is_descriptive_only(self):
        nodes = tuple(f"n{index}" for index in range(10))
        edges = tuple((f"n{2 * index}", f"n{2 * index + 1}") for index in range(5))
        specs = specs_for()
        report = self.preflight(
            "low", specs, edges=edges, nodes=nodes,
            admissible=full_family(nodes), attempt_budget=1,
        )
        key = report.keys[0]
        self.assertFalse(key.degenerate)
        self.assertGreater(key.changed_edges, 0)
        self.assertLess(key.changed_fraction, LOW_CHANGE_THRESHOLD)
        self.assertTrue(key.low_change)
        self.assertEqual(report.low_change_count, 1)

    def test_counts_and_the_default_budget_are_recorded(self):
        specs = specs_for()
        report = self.preflight("base", specs, edges=BASE_EDGES)
        key = report.keys[0]
        self.assertFalse(key.degenerate)
        self.assertEqual(key.attempt_budget, default_attempt_budget(len(BASE_EDGES)))
        self.assertEqual(key.attempts, key.attempt_budget)
        self.assertEqual(key.changed_fraction, key.changed_edges / len(BASE_EDGES))
        self.assertEqual(report.degenerate_count, 0)
        self.assertEqual(report.total, 1)


class MixingBudgetPlateauTests(unittest.TestCase):
    """STOP-2b: the fast synthetic plateau test for the rewire's mixing budget.

    The graphs are shaped like the real Arm 1 graphs — 30 nodes, the D-033
    family's 860 ordered pairs and a plausible edge-count range — but are
    synthetic and seeded, so no fit, freeze or Phase 3 input is read.  The
    ladder's reference is ten times the starting budget; the hard-coded
    constant must be the smallest point within five percentage points of it.
    """

    NODES = tuple(f"n{index:02d}" for index in range(30))
    BLOCKED = frozenset(
        frozenset((f"n{left:02d}", f"n{right:02d}"))
        for left, right in ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
    )
    SIZES = (20, 60, 120)
    FOLDS = (40, 41)
    LADDER = ((100, 1_000), (200, 2_000), (400, 4_000), (800, 8_000), (1_000, 10_000))
    GRAPH_SEED = 20_261_123
    TOLERANCE = 0.05
    TRIPWIRE = 0.40

    @classmethod
    def setUpClass(cls):
        cls.family = tuple(
            (source, target)
            for source in cls.NODES for target in cls.NODES
            if source != target and frozenset((source, target)) not in cls.BLOCKED
        )
        cls.graphs = {}
        for size in cls.SIZES:
            rng = random.Random(cls.GRAPH_SEED + size)
            cls.graphs[size] = tuple(
                cls.family[position]
                for position in rng.sample(range(len(cls.family)), size)
            )
        cls.means = {}
        cls.per_size = {}
        for per_edge, floor in cls.LADDER:
            fractions = []
            per_size = {}
            for size in cls.SIZES:
                size_fractions = []
                for fold_id in cls.FOLDS:
                    result = rewire_edges(
                        cls.source(cls.graphs[size], fold_id), cls.NODES, cls.family,
                        floor=FLOOR, attempt_budget=max(floor, per_edge * size),
                    )
                    size_fractions.append(result.changed_fraction)
                    fractions.append(result.changed_fraction)
                per_size[size] = mean(size_fractions)
            cls.means[(per_edge, floor)] = mean(fractions)
            cls.per_size[(per_edge, floor)] = per_size

    @classmethod
    def source(cls, edges, fold_id):
        window = window_for(HORIZON, fold_id)
        return EdgeSet(
            fold=window,
            edges=edges,
            estimator="granger",
            arm="arm1",
            lag_order=6,
            estimation_start=window.train_start,
            estimation_end=last_label_eligible_origin(window, HORIZON),
            horizon=HORIZON,
        )

    @classmethod
    def table(cls):
        reference = cls.LADDER[-1]
        lines = [
            f"nodes={len(cls.NODES)} family={len(cls.family)} sizes={cls.SIZES} "
            f"folds={cls.FOLDS}",
            f"reference {reference[0]}/{reference[1]}: mean {cls.means[reference]:.4f}",
        ]
        for point in cls.LADDER:
            lines.append(
                f"{point[0]}/{point[1]}: mean {cls.means[point]:.4f} "
                f"delta {cls.means[point] - cls.means[reference]:+.4f} "
                f"per-size {[round(cls.per_size[point][size], 4) for size in cls.SIZES]}"
            )
        return "\n".join(lines)

    def test_the_plateau_is_above_the_tripwire(self):
        reference = self.means[self.LADDER[-1]]
        self.assertGreaterEqual(
            reference,
            self.TRIPWIRE,
            "STOP-2b tripwire: the realistic synthetic graphs plateau under 40% "
            f"changed ({reference:.4f}); stop and report to the owner.\n{self.table()}",
        )

    def test_the_chosen_budget_is_the_smallest_adequate_ladder_point(self):
        reference = self.means[self.LADDER[-1]]
        adequate = [
            point for point in self.LADDER
            if abs(self.means[point] - reference) <= self.TOLERANCE
        ]
        self.assertTrue(adequate, self.table())
        self.assertEqual(
            CHOSEN_ATTEMPT_BUDGET,
            adequate[0],
            "the hard-coded rewire budget is not the smallest ladder point within "
            f"5pp of the 10x reference.\n{self.table()}",
        )
        per_edge, floor = CHOSEN_ATTEMPT_BUDGET
        self.assertEqual((per_edge, floor), (ATTEMPTS_PER_EDGE, MIN_ATTEMPTS))
        for size in self.SIZES:
            with self.subTest(size=size):
                self.assertEqual(
                    default_attempt_budget(size), max(floor, per_edge * size),
                )


class ControlGraphReportTests(unittest.TestCase):
    def source(self):
        from types import SimpleNamespace

        window = fold()
        record = SimpleNamespace(final_edges=BASE_EDGES, estimator="correlation", lag_order=1)
        return source_edgeset(record, fold=window, horizon=HORIZON, excluded_pairs=())

    def test_source_edgeset_keeps_the_spearman_fallback_provenance(self):
        source = self.source()
        self.assertEqual((source.estimator, source.lag_order, source.arm), ("correlation", 1, "arm1"))

    def test_arm4_records_the_fallback_source_and_both_graph_digests(self):
        source = self.source()
        graph = control_graph(
            "arm4", node_ids=NODES, horizon=HORIZON, fold_id=FOLD_ID, floor=FLOOR,
            source=source, source_edge_index=build_edge_index(source, NODES),
            source_fallback=True, admissible=FULL_FAMILY,
        )
        self.assertEqual(graph.edge_index.key.arm, "arm4")
        self.assertEqual(graph.report["source_estimator"], "correlation")
        self.assertTrue(graph.report["source_fallback"])
        self.assertEqual(graph.report["source_lag_order"], 1)
        self.assertRegex(str(graph.report["source_graph_digest"]), r"^[0-9a-f]{64}$")
        self.assertRegex(str(graph.report["rewired_graph_digest"]), r"^[0-9a-f]{64}$")
        self.assertIn("changed_fraction", graph.report)
        self.assertIn("degenerate", graph.report)

    def test_arm5_records_the_zero_graph_status(self):
        graph = control_graph(
            "arm5", node_ids=NODES, horizon=HORIZON, fold_id=FOLD_ID, floor=FLOOR,
        )
        self.assertEqual(tuple(graph.edge_index.edge_index.shape), (2, 0))
        self.assertTrue(graph.report["empty_graph"])
        self.assertIsNone(graph.report["source_graph_digest"])
        self.assertEqual((graph.report["attempts"], graph.report["accepted"]), (0, 0))

    def test_the_report_round_trips_with_its_schema(self):
        graph = control_graph(
            "arm5", node_ids=NODES, horizon=HORIZON, fold_id=FOLD_ID, floor=FLOOR,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = write_rewire_report(
                Path(directory) / "rewire_report.json", [graph.report],
                freeze_digest="f" * 64, period="test", arms=("arm4", "arm5"), node_ids=NODES,
            )
            document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(document["schema"], REWIRE_REPORT_SCHEMA)
        self.assertEqual(document["node_ids"], list(NODES))
        self.assertEqual(len(document["keys"]), 1)

    def test_worker_device_class_matches_the_parent_on_cpu(self):
        from abacus_core.model.device import device_class

        self.assertEqual(worker_device_class("cpu"), device_class("cpu"))


if __name__ == "__main__":
    unittest.main()
