"""DU-015 power screen: p = 3, two BH thresholds, the screen fold, the MDE gate."""
from __future__ import annotations

import hashlib
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import pandas as pd
import torch

from abacus_core.experiment_contracts import (
    ContractViolation,
    EdgeSet,
    last_label_eligible_origin,
)
from abacus_core.model.edges import (
    RELATION_MACRO_TO_CORPORATE,
    RELATION_MACRO_TO_MACRO,
    build_edge_index,
)
from abacus_core.timing import FoldWindow, TimingError, TimingPolicy
from abacus_core.tuning.controls import (
    POWER_REWIRE_NAMESPACE_RELATION_1,
    REWIRE_NAMESPACE,
    combine_typed_edge_index,
    control_graph,
    digest_of_graph,
)
from abacus_core.tuning.graph import (
    GRAPH_BLOCK_MARKERS,
    PairFamilyInputs,
    build_graph,
    load_graph_definitions,
)
from abacus_core.tuning.power_screen import (
    POWER_BH_Q_RELAXED,
    POWER_CAUSE_COLS,
    POWER_DESIGN_WIDTH,
    POWER_FAMILY_SIZE,
    POWER_LAG_COUNT,
    POWER_REFERENCE_H1,
    POWER_REFERENCE_LONG,
    POWER_SCREEN_MONTHS,
    build_power_graph,
    build_power_graphs_for_floors,
    build_power_raw_pairs,
    feasibility_gate,
    feasibility_mde,
    power_namespace,
    power_screen_fold,
    power_screen_n_obs,
    run_power_family,
    select_power_family,
)
from abacus_core.tuning.registry import (
    DF_FLOORS,
    GRANGER_LAG_COUNT,
    PRIMARY_REFERENCE_LONG_HORIZON,
    registry_digest,
)

POLICY = hashlib.sha256(b"power-screen-synthetic").hexdigest()


def synthetic_fold(rows: int, horizon: int, fold_id: int = 0) -> FoldWindow:
    ends = pd.date_range("1990-01-31", periods=rows + horizon + 4, freq="ME")
    return FoldWindow(
        train_positions=tuple(range(rows)),
        validation_positions=(),
        purge_positions=tuple(range(rows, rows + horizon)),
        embargo_positions=(rows + horizon,),
        test_positions=(rows + horizon + 1, rows + horizon + 2, rows + horizon + 3),
        month_ends=tuple(ends),
        policy_identity=POLICY,
        fold_id=fold_id,
    )


def long_fold(train_rows: int, horizon: int, history: int, fold_id: int = 40) -> FoldWindow:
    """A model fold whose test_start has ``history`` months behind it."""
    gap = horizon + max(3, horizon - 1)
    test_len = 3
    total = history + gap + test_len
    train_end = history - gap
    train_start = train_end - train_rows
    ends = pd.date_range("1990-01-31", periods=total, freq="ME")
    return FoldWindow(
        train_positions=tuple(range(train_start, train_end)),
        validation_positions=(),
        purge_positions=tuple(range(train_end, train_end + horizon)),
        embargo_positions=tuple(range(train_end + horizon, history)),
        test_positions=tuple(range(history, history + test_len)),
        month_ends=tuple(ends),
        policy_identity=POLICY,
        fold_id=fold_id,
    )


def complete_panel(rows: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    index = pd.period_range("1990-01", periods=rows, freq="M")
    z = pd.DataFrame({node: rng.standard_normal(rows) for node in ("A", "B", "C")}, index=index)
    z["A"] = 0.8 * z["B"].shift(1).fillna(0.0) + 0.1 * rng.standard_normal(rows)
    return z.diff().fillna(0.0), z


def family_inputs(fold: FoldWindow, horizon: int, rows: int | None = None) -> PairFamilyInputs:
    length = rows if rows is not None else len(fold.month_ends)
    changes, standardized = complete_panel(length)
    changes.index = pd.PeriodIndex(pd.DatetimeIndex(fold.month_ends[:length]).to_period("M"))
    standardized.index = changes.index
    return PairFamilyInputs(
        changes=changes, standardized=standardized, fold=fold, horizon=horizon,
        nodes=("A", "B", "C"),
    )


def fake_pvalue(y, design, cause_cols, key, **kwargs):
    return 1.0, 0.5


class OriginalScreenUnchangedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    def test_pinned_markers_and_registry_digest_are_unchanged(self) -> None:
        self.assertEqual(GRAPH_BLOCK_MARKERS[0].marker, "GRANGER_P = 6")
        self.assertEqual(self.definitions.constants["GRANGER_P"], GRANGER_LAG_COUNT)
        self.assertEqual(self.definitions.constants["_CAUSE_COLS"], (7, 8, 9, 10, 11, 12))
        self.assertEqual(PRIMARY_REFERENCE_LONG_HORIZON, "fixed_b_hac")
        digest = registry_digest()
        self.assertEqual(len(digest), 64)

    def test_original_h1_is_wild_hc3_and_h3_is_fixedb(self) -> None:
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        table = self.definitions.run_family(inputs, 30, {})
        tested = table.loc[table["status"] == "tested"]
        self.assertTrue(len(tested) > 0)
        self.assertTrue((tested["reference"] == "wild_hc3").all())
        self.assertEqual(int(self.definitions.constants["GRANGER_P"]), 6)

        with mock.patch.object(type(self.definitions), "run_family", wraps=self.definitions.run_family):
            keys = self.definitions.primary_reference(3, 30)
        self.assertEqual(keys, "fixedb")
        ns = self.definitions.binding(30)
        self.assertEqual(ns["primary_reference"](3), "fixedb")
        self.assertEqual(ns["primary_reference"](1), "wild_hc3")

    def test_original_graph_is_relation_0_only(self) -> None:
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        record = build_graph(inputs, self.definitions, floor=15)
        edgeset = EdgeSet(
            fold=inputs.fold,
            edges=record.final_edges,
            estimator=record.estimator,
            arm="arm1",
            lag_order=record.lag_order,
            estimation_start=inputs.fold.train_start,
            estimation_end=last_label_eligible_origin(inputs.fold, 1),
            horizon=1,
        )
        index = build_edge_index(edgeset, inputs.nodes)
        self.assertTrue(all(int(t) == RELATION_MACRO_TO_MACRO for t in index.edge_type.tolist()))
        first = digest_of_graph(index.edge_index, index.edge_type, inputs.nodes)
        second = digest_of_graph(index.edge_index, index.edge_type, inputs.nodes)
        self.assertEqual(first, second)

    def test_original_edgeset_still_refuses_an_early_estimation_start(self) -> None:
        fold = synthetic_fold(60, 1)
        early = fold.train_start - pd.offsets.MonthEnd(1)
        with self.assertRaises(ContractViolation):
            EdgeSet(
                fold=fold, edges=(), estimator="none", arm="arm1", lag_order=6,
                estimation_start=early, estimation_end=fold.train_end,
            )

    def test_timing_policy_still_refuses_a_20_year_window(self) -> None:
        with self.assertRaises(TimingError):
            TimingPolicy(mode="rolling", rolling_window_years=20, validation_months=0, test_months=3)


class PowerNamespaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()
        cls.ns = power_namespace(cls.definitions, 30)

    def test_overridden_helpers_accept_three_cause_columns(self) -> None:
        rng = np.random.default_rng(0)
        n, k = 80, 11
        X = np.column_stack([np.ones(n), rng.normal(size=(n, k - 1))])
        y = rng.normal(size=n)
        hac = self.ns["hac_wald_statsmodels"](y, X, POWER_CAUSE_COLS, 5)
        numpy_hac = self.ns["hac_wald_numpy"](y, X, POWER_CAUSE_COLS, 5)
        ols = self.ns["ols_f_test"](y, X, POWER_CAUSE_COLS)
        self.assertAlmostEqual(float(hac["wald"]), 3.0 * float(hac["stat"]), places=8)
        self.assertAlmostEqual(float(numpy_hac["wald"]), 3.0 * float(numpy_hac["stat"]), places=10)
        self.assertEqual(int(numpy_hac["df_resid"]), n - k)
        self.assertIn("p_ols", ols)
        original = self.definitions.binding(30)
        with self.assertRaises(AssertionError):
            original["hac_wald_statsmodels"](y, X, POWER_CAUSE_COLS, 5)

    def test_original_markers_are_not_edited(self) -> None:
        self.assertEqual(GRAPH_BLOCK_MARKERS[0].marker, "GRANGER_P = 6")
        self.assertEqual(self.definitions.constants["GRANGER_P"], 6)
        self.assertEqual(self.ns["GRANGER_P"], POWER_LAG_COUNT)


class ScreenFoldTests(unittest.TestCase):
    def test_test_rows_are_240_months_before_test_start(self) -> None:
        model = long_fold(train_rows=120, horizon=6, history=240, fold_id=40)
        self.assertEqual(int(model.test_positions[0]) - POWER_SCREEN_MONTHS, 0)
        screen = power_screen_fold(model)
        self.assertEqual(screen.fold_id, model.fold_id)
        self.assertEqual(screen.test_positions, model.test_positions)
        self.assertEqual(screen.purge_positions, model.purge_positions)
        self.assertEqual(screen.embargo_positions, model.embargo_positions)
        self.assertEqual(screen.train_positions[0], 0)
        self.assertEqual(screen.train_positions[-1], model.train_positions[-1])
        gap = len(model.purge_positions) + len(model.embargo_positions)
        self.assertGreater(gap, 0)
        self.assertEqual(len(screen.train_positions), POWER_SCREEN_MONTHS - gap)
        excluded = set(range(screen.train_positions[-1] + 1, int(model.test_positions[0])))
        self.assertEqual(excluded, set(model.purge_positions) | set(model.embargo_positions))
        self.assertNotEqual(screen.policy_identity, model.policy_identity)
        self.assertEqual(len(screen.policy_identity), 64)
        bound = last_label_eligible_origin(screen, 6)
        self.assertLessEqual(bound, screen.train_end)
        EdgeSet(
            fold=screen, edges=(), estimator="granger", arm="arm1", lag_order=3,
            estimation_start=screen.train_start, estimation_end=bound, horizon=6,
        )

    def test_model_policy_stays_ten_years(self) -> None:
        model = long_fold(train_rows=120, horizon=1, history=240)
        self.assertEqual(len(model.train_positions), 120)
        screen = power_screen_fold(model)
        self.assertGreater(len(screen.train_positions), len(model.train_positions))
        with self.assertRaises(TimingError):
            TimingPolicy(mode="rolling", rolling_window_years=20, validation_months=0, test_months=3)

    def test_missing_history_is_refused(self) -> None:
        fold = synthetic_fold(60, 1)
        with self.assertRaises(ContractViolation):
            power_screen_fold(fold)


class PowerFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    def test_design_width_cause_columns_and_h1_bootstrap(self) -> None:
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        with mock.patch(
            "abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=fake_pvalue,
        ) as wild, mock.patch(
            "abacus_core.tuning.power_screen.dependent_wild_hac_pvalue", side_effect=AssertionError("h>1"),
        ):
            table = run_power_family(inputs, self.definitions, floor=15)
        tested = table.loc[table["status"] == "tested"]
        self.assertTrue(len(tested) > 0)
        self.assertTrue((tested["df_resid"] == tested["n_obs"] - POWER_DESIGN_WIDTH).all())
        self.assertTrue((tested["reference"] == POWER_REFERENCE_H1).all())
        self.assertTrue(wild.called)
        args = wild.call_args[0]
        self.assertEqual(tuple(args[2]), POWER_CAUSE_COLS)
        self.assertEqual(args[1].shape[1], POWER_DESIGN_WIDTH)

    def test_h_greater_than_one_calls_the_dependent_bootstrap(self) -> None:
        inputs = family_inputs(synthetic_fold(60, 6), 6)
        with mock.patch(
            "abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=AssertionError("h=1"),
        ), mock.patch(
            "abacus_core.tuning.power_screen.dependent_wild_hac_pvalue", side_effect=fake_pvalue,
        ) as dep:
            table = run_power_family(inputs, self.definitions, floor=15)
        tested = table.loc[table["status"] == "tested"]
        self.assertTrue((tested["reference"] == POWER_REFERENCE_LONG).all())
        self.assertTrue(dep.called)
        self.assertEqual(dep.call_args.kwargs["horizon"], 6)

    def test_validation_rows_are_the_fold_granger_rows(self) -> None:
        fold = synthetic_fold(60, 1)
        inputs = family_inputs(fold, 1)
        ns = power_namespace(self.definitions, 15)
        expected = list(ns["granger_rows"](fold, 1))
        with mock.patch("abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=fake_pvalue):
            cache = build_power_raw_pairs(inputs, self.definitions, floor=15)
        self.assertEqual(cache.row_count, len(expected))

    def test_pair_design_is_not_called(self) -> None:
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        ns = power_namespace(self.definitions, 15)
        with mock.patch.dict(ns, {"pair_design": mock.Mock(side_effect=AssertionError("pair_design"))}):
            with mock.patch("abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=fake_pvalue):
                run_power_family(inputs, self.definitions, floor=15)


class PowerEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    def _table(self, p_by_pair: dict[tuple[str, str], float], horizon: int = 1) -> pd.DataFrame:
        records = []
        for cause, effect in (("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"), ("B", "C"), ("C", "B")):
            p_raw = p_by_pair.get((cause, effect))
            records.append(
                {
                    "fold_id": 0, "h": horizon, "cause": cause, "effect": effect,
                    "status": "tested" if p_raw is not None else "overlap",
                    "n_obs": 50.0, "df_resid": 39.0,
                    "reference": POWER_REFERENCE_H1,
                    "stat_primary": 1.0, "p_raw": p_raw if p_raw is not None else np.nan,
                    "stat": 1.0, "wald": 3.0, "p_F": 0.4, "stat_ols": 1.0, "p_ols": 0.4,
                }
            )
        return pd.DataFrame.from_records(records)

    def test_thresholds_assign_disjoint_relations_and_skip_slot_2(self) -> None:
        # One pair well below 0.05, one between 0.05 and 0.10, the rest large.
        table = self._table({("A", "B"): 1e-6, ("B", "C"): 0.06, ("C", "A"): 0.4})
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        record = select_power_family(table, inputs, self.definitions, floor=15)
        self.assertEqual(record.relation_0, (("A", "B"),))
        self.assertEqual(record.relation_1, (("B", "C"),))
        self.assertFalse(record.fallback)
        types = set(int(t) for t in record.edge_index.edge_type.tolist())
        self.assertEqual(types, {RELATION_MACRO_TO_MACRO, RELATION_MACRO_TO_CORPORATE})
        pairs = list(zip(
            record.edge_index.edge_index[0].tolist(),
            record.edge_index.edge_index[1].tolist(),
        ))
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertNotIn(2, record.edge_index.edge_type.tolist())

    def test_empty_both_sets_falls_back_as_relation_0(self) -> None:
        table = self._table({("A", "B"): 0.9, ("B", "A"): 0.8})
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        record = select_power_family(table, inputs, self.definitions, floor=15)
        self.assertTrue(record.fallback)
        self.assertEqual(record.relation_1, ())
        self.assertTrue(record.relation_0)
        self.assertTrue(all(int(t) == RELATION_MACRO_TO_MACRO for t in record.edge_index.edge_type.tolist()))
        self.assertEqual(record.estimator, "correlation")

    def test_relation_1_alone_does_not_fall_back(self) -> None:
        table = self._table({("A", "B"): 0.04, ("B", "A"): 0.9})
        inputs = family_inputs(synthetic_fold(60, 1), 1)
        record = select_power_family(table, inputs, self.definitions, floor=15)
        self.assertFalse(record.fallback)
        self.assertEqual(record.relation_0, ())
        self.assertEqual(record.relation_1, (("A", "B"),))

    def test_merged_index_is_sorted_and_digest_covers_relations(self) -> None:
        fold = synthetic_fold(60, 1)
        template = EdgeSet(
            fold=fold, edges=(("A", "B"), ("B", "C")), estimator="granger", arm="arm1",
            lag_order=3, estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, 1), horizon=1,
        )
        index = combine_typed_edge_index(
            {0: (("B", "C"),), 1: (("A", "B"),)}, template, ("A", "B", "C"),
        )
        pairs = list(zip(index.edge_index[0].tolist(), index.edge_index[1].tolist()))
        self.assertEqual(pairs, sorted(pairs))
        digest = digest_of_graph(index.edge_index, index.edge_type, ("A", "B", "C"))
        flipped = torch.stack([index.edge_index[0], index.edge_index[1]])
        self.assertEqual(digest, digest_of_graph(flipped, index.edge_type, ("A", "B", "C")))
        other_types = torch.zeros_like(index.edge_type)
        self.assertNotEqual(digest, digest_of_graph(index.edge_index, other_types, ("A", "B", "C")))

    def test_duplicate_pair_across_relations_is_refused(self) -> None:
        fold = synthetic_fold(60, 1)
        template = EdgeSet(
            fold=fold, edges=(("A", "B"),), estimator="granger", arm="arm1",
            lag_order=3, estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, 1), horizon=1,
        )
        with self.assertRaises(ContractViolation):
            combine_typed_edge_index(
                {0: (("A", "B"),), 1: (("A", "B"),)}, template, ("A", "B", "C"),
            )


class PowerRewireTests(unittest.TestCase):
    NODES = ("cpi", "oil", "rate", "jobs")
    FAMILY = tuple(
        (s, t)
        for s in ("cpi", "oil", "rate", "jobs")
        for t in ("cpi", "oil", "rate", "jobs")
        if s != t
    )

    def fold(self) -> FoldWindow:
        months = tuple(pd.date_range("1990-01-31", periods=140, freq="ME"))
        return FoldWindow(
            train_positions=tuple(range(109)),
            validation_positions=(),
            test_positions=tuple(range(120, 132)),
            purge_positions=tuple(range(109, 115)),
            embargo_positions=tuple(range(115, 120)),
            month_ends=months,
            policy_identity="a" * 64,
            fold_id=3,
        )

    def edgeset(self, edges: tuple[tuple[str, str], ...]) -> EdgeSet:
        window = self.fold()
        return EdgeSet(
            fold=window, edges=edges, estimator="granger", arm="arm1", lag_order=3,
            estimation_start=window.train_start,
            estimation_end=last_label_eligible_origin(window, 6), horizon=6,
        )

    def degrees(self, edges: tuple[tuple[str, str], ...]) -> tuple[dict[str, int], dict[str, int]]:
        out = {node: 0 for node in self.NODES}
        incoming = {node: 0 for node in self.NODES}
        for source, target in edges:
            out[source] += 1
            incoming[target] += 1
        return out, incoming

    def test_per_relation_rewire_preserves_degrees_and_does_not_cross(self) -> None:
        rel0_edges = (("oil", "rate"), ("rate", "cpi"), ("jobs", "cpi"))
        rel1_edges = (("cpi", "jobs"), ("oil", "cpi"), ("rate", "jobs"))
        source = self.edgeset(rel0_edges + rel1_edges)
        rel0 = replace(source, edges=rel0_edges)
        rel1 = replace(source, edges=rel1_edges)
        typed = combine_typed_edge_index(
            {0: rel0_edges, 1: rel1_edges}, source, self.NODES,
        )
        graph = control_graph(
            "arm4", node_ids=self.NODES, horizon=6, fold_id=3, floor=30,
            source=source, source_edge_index=typed,
            admissible=self.FAMILY,
            relation_sources={0: rel0, 1: rel1},
        )
        pairs = list(zip(
            [self.NODES[i] for i in graph.edge_index.edge_index[0].tolist()],
            [self.NODES[i] for i in graph.edge_index.edge_index[1].tolist()],
        ))
        types = graph.edge_index.edge_type.tolist()
        got0 = tuple(pair for pair, rel in zip(pairs, types) if rel == 0)
        got1 = tuple(pair for pair, rel in zip(pairs, types) if rel == 1)
        self.assertEqual(self.degrees(got0), self.degrees(rel0_edges))
        self.assertEqual(self.degrees(got1), self.degrees(rel1_edges))
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertIn("relations", graph.report)
        self.assertIn("0", graph.report["relations"])
        self.assertIn("1", graph.report["relations"])
        self.assertIn("changed_fraction", graph.report)
        self.assertIn("low_change", graph.report)

    def test_no_relation_1_equals_todays_arm4(self) -> None:
        edges = (("oil", "rate"), ("rate", "cpi"), ("jobs", "cpi"), ("cpi", "jobs"))
        source = self.edgeset(edges)
        index = build_edge_index(source, self.NODES)
        today = control_graph(
            "arm4", node_ids=self.NODES, horizon=6, fold_id=3, floor=30,
            source=source, source_edge_index=index, admissible=self.FAMILY,
        )
        power = control_graph(
            "arm4", node_ids=self.NODES, horizon=6, fold_id=3, floor=30,
            source=source, source_edge_index=index, admissible=self.FAMILY,
            relation_sources={0: source},
        )
        self.assertEqual(
            today.edge_index.edge_index.tolist(), power.edge_index.edge_index.tolist(),
        )
        self.assertEqual(today.report["seed"], power.report["seed"])
        self.assertNotIn("relations", power.report)

    def test_relation_1_uses_the_new_namespace(self) -> None:
        rel0_edges = (("oil", "rate"), ("rate", "cpi"))
        rel1_edges = (("cpi", "jobs"), ("jobs", "oil"))
        source = self.edgeset(rel0_edges + rel1_edges)
        rel0 = replace(source, edges=rel0_edges)
        rel1 = replace(source, edges=rel1_edges)
        from abacus_core.tuning.controls import RewireKey, rewire_seed
        key = RewireKey(horizon=6, fold_id=3, floor=30)
        self.assertNotEqual(
            rewire_seed(key, REWIRE_NAMESPACE),
            rewire_seed(key, POWER_REWIRE_NAMESPACE_RELATION_1),
        )
        typed = combine_typed_edge_index({0: rel0_edges, 1: rel1_edges}, source, self.NODES)
        graph = control_graph(
            "arm4", node_ids=self.NODES, horizon=6, fold_id=3, floor=30,
            source=source, source_edge_index=typed, admissible=self.FAMILY,
            relation_sources={0: rel0, 1: rel1},
        )
        self.assertEqual(
            graph.report["relations"]["0"]["seed"], rewire_seed(key, REWIRE_NAMESPACE),
        )
        self.assertEqual(
            graph.report["relations"]["1"]["seed"],
            rewire_seed(key, POWER_REWIRE_NAMESPACE_RELATION_1),
        )

    def test_arm5_still_sets_zero_graph(self) -> None:
        graph = control_graph("arm5", node_ids=self.NODES, horizon=6, fold_id=3, floor=30)
        self.assertTrue(graph.report["empty_graph"])
        self.assertEqual(tuple(graph.edge_index.edge_index.shape), (2, 0))


class FeasibilityGateTests(unittest.TestCase):
    def test_240_row_geometry_matches_du015_figures(self) -> None:
        report = feasibility_gate((240,))
        self.assertAlmostEqual(report.median_mde, 0.05, delta=0.01)
        self.assertAlmostEqual(report.median_lone_edge_mde, 0.11, delta=0.01)
        self.assertAlmostEqual(report.lone_edge_alpha, POWER_BH_Q_RELAXED / POWER_FAMILY_SIZE)
        self.assertTrue(report.runs)
        self.assertEqual(feasibility_mde(240), report.median_mde)

    def test_gate_refuses_when_median_mde_is_above_the_ceiling(self) -> None:
        small = feasibility_gate((40,))
        self.assertGreaterEqual(small.median_mde, 0.10)
        self.assertFalse(small.runs)


class PowerScreenNObsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    def test_returns_minimum_n_obs_when_a_series_starts_late_on_240_month_screen(self) -> None:
        screen = power_screen_fold(long_fold(train_rows=120, horizon=1, history=240, fold_id=40))
        inputs = family_inputs(screen, 1)
        changes = inputs.changes.copy()
        standardized = inputs.standardized.copy()
        changes.iloc[:60, changes.columns.get_loc("C")] = np.nan
        standardized.iloc[:60, standardized.columns.get_loc("C")] = np.nan
        late_inputs = PairFamilyInputs(
            changes=changes,
            standardized=standardized,
            fold=screen,
            horizon=1,
            nodes=inputs.nodes,
        )
        with mock.patch("abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=fake_pvalue):
            graph = build_power_graph(late_inputs, self.definitions, floor=30)
        self.assertGreater(len(set(graph.n_obs)), 1)
        got = power_screen_n_obs(late_inputs, self.definitions, floor=30)
        self.assertEqual(got, min(graph.n_obs))
        self.assertLess(got, max(graph.n_obs))

    def test_raises_when_no_admissible_pair_clears_floor(self) -> None:
        screen = power_screen_fold(long_fold(train_rows=120, horizon=1, history=240, fold_id=40))
        inputs = family_inputs(screen, 1)
        empty = PairFamilyInputs(
            changes=pd.DataFrame(np.nan, index=inputs.changes.index, columns=inputs.changes.columns),
            standardized=pd.DataFrame(
                np.nan, index=inputs.standardized.index, columns=inputs.standardized.columns,
            ),
            fold=screen,
            horizon=1,
            nodes=inputs.nodes,
        )
        with self.assertRaises(ContractViolation):
            power_screen_n_obs(empty, self.definitions, floor=30)


class PowerFloorCachingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    def _mixed_df_inputs(self, horizon: int) -> PairFamilyInputs:
        """3-node panel where cause='C' has df_resid == 20, cause='B' has 17, cause='A' >= 30."""
        fold = synthetic_fold(60, horizon)
        inputs = family_inputs(fold, horizon)
        standardized = inputs.standardized.copy()
        ns = power_namespace(self.definitions, min(DF_FLOORS))
        rows = pd.PeriodIndex(ns["granger_rows"](fold, horizon), freq="M")
        for node, target_df in (("C", 20), ("B", 17)):
            keep = target_df + POWER_DESIGN_WIDTH + (POWER_LAG_COUNT - 1)
            standardized.loc[rows[: len(rows) - keep], node] = np.nan
        return PairFamilyInputs(
            changes=inputs.changes,
            standardized=standardized,
            fold=fold,
            horizon=horizon,
            nodes=inputs.nodes,
        )

    def test_matches_per_floor_build_power_graph_at_every_floor(self) -> None:
        for horizon in (1, 3):
            inputs = self._mixed_df_inputs(horizon)
            cached = build_power_graphs_for_floors(inputs, self.definitions)
            self.assertEqual([record.floor for record in cached], list(DF_FLOORS))
            for record in cached:
                with self.subTest(horizon=horizon, floor=record.floor):
                    fresh = build_power_graph(inputs, self.definitions, floor=record.floor)
                    self.assertEqual(
                        (record.floor, record.record_digest, record.final_digest, record.tested, record.n_obs),
                        (fresh.floor, fresh.record_digest, fresh.final_digest, fresh.tested, fresh.n_obs),
                    )
                    self.assertEqual(record.relation_0, fresh.relation_0)
                    self.assertEqual(record.relation_1, fresh.relation_1)
                    self.assertEqual(record.fallback, fresh.fallback)
                    self.assertEqual(record.candidate_digest, fresh.candidate_digest)
                    self.assertEqual(record.raw_digest, fresh.raw_digest)
                    self.assertEqual(record.edge_index.edge_index.tolist(), fresh.edge_index.edge_index.tolist())
                    self.assertEqual(record.edge_index.edge_type.tolist(), fresh.edge_index.edge_type.tolist())

    def test_runs_power_family_once_at_minimum_floor_across_all_floors(self) -> None:
        inputs = self._mixed_df_inputs(1)
        for requested in (DF_FLOORS, tuple(reversed(DF_FLOORS))):
            with self.subTest(floors=requested):
                with mock.patch(
                    "abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=fake_pvalue,
                ), mock.patch(
                    "abacus_core.tuning.power_screen.run_power_family", wraps=run_power_family,
                ) as spy:
                    records = build_power_graphs_for_floors(inputs, self.definitions, floors=requested)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(spy.call_args.kwargs["floor"], min(DF_FLOORS))
                self.assertEqual(tuple(record.floor for record in records), requested)

    def test_df_20_pair_included_at_floor_15_and_excluded_at_floor_30(self) -> None:
        inputs = self._mixed_df_inputs(1)
        with mock.patch("abacus_core.tuning.power_screen.wild_hc3_pvalue", side_effect=fake_pvalue):
            raw = build_power_raw_pairs(inputs, self.definitions, floor=15).table
            ca_row = raw.loc[(raw["cause"] == "C") & (raw["effect"] == "A")].iloc[0]
            self.assertEqual(int(ca_row["df_resid"]), 20)
            self.assertEqual(int(ca_row["n_obs"]), 20 + POWER_DESIGN_WIDTH)

            records = {
                record.floor: record
                for record in build_power_graphs_for_floors(
                    inputs, self.definitions, floors=(30, 20, 15),
                )
            }
            fresh_by_floor = {
                floor: build_power_graph(inputs, self.definitions, floor=floor)
                for floor in (30, 20, 15)
            }

        self.assertIn(("C", "A"), records[15].tested)
        self.assertIn(("C", "A"), records[20].tested)
        self.assertNotIn(("C", "A"), records[30].tested)
        self.assertIn(("B", "A"), records[15].tested)
        self.assertNotIn(("B", "A"), records[20].tested)
        self.assertNotIn(("B", "A"), records[30].tested)
        self.assertIn(("A", "B"), records[30].tested)
        self.assertEqual(len(records[15].tested), 6)
        self.assertEqual(len(records[20].tested), 4)
        self.assertEqual(len(records[30].tested), 2)
        for floor in (30, 20, 15):
            self.assertEqual(
                (
                    records[floor].floor,
                    records[floor].record_digest,
                    records[floor].final_digest,
                    records[floor].tested,
                    records[floor].n_obs,
                ),
                (
                    fresh_by_floor[floor].floor,
                    fresh_by_floor[floor].record_digest,
                    fresh_by_floor[floor].final_digest,
                    fresh_by_floor[floor].tested,
                    fresh_by_floor[floor].n_obs,
                ),
            )

    def test_invalid_floor_is_refused_before_running_family(self) -> None:
        inputs = self._mixed_df_inputs(1)
        with (
            mock.patch(
                "abacus_core.tuning.power_screen.run_power_family", side_effect=AssertionError("must not run"),
            ),
            self.assertRaises(ContractViolation),
        ):
            build_power_graphs_for_floors(inputs, self.definitions, floors=(15, 99))


if __name__ == "__main__":
    unittest.main()
