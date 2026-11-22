"""Contract tests for the df-only graph adapter (Task 6a.1.2).

Two layers, deliberately kept apart:

* **Loader** — synthetic export text proves the adapter executes only the block
  its markers name, and refuses a marker that is missing or ambiguous.
* **Semantics** — the *real* notebook definitions, loaded read-only from
  ``notebook/Abacus_Unified_STGNN_FINAL.py``, driven with synthetic pair-test
  inputs: hand-built family tables for the BH and fallback rules, and
  hand-built monthly panels for df eligibility, rank exclusion and the
  30-observation fallback minimum.

No expectation below is read back from the adapter.  Every BH value, edge and
count is either transcribed from spec A.3/A.3.2/A.3.3 or derived from the
synthetic fixture by hand.  Nothing here acquires data or claims a real graph:
the real canonical inputs need PR #201 and are refused, not imitated.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import pickle
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.timing import FoldWindow
from abacus_core.tuning import registry
from abacus_core.model import graph_parallel as gp
from abacus_core.tuning.graph import (
    CANONICAL_PREREQUISITES,
    GRAPH_BLOCK_MARKERS,
    GraphReadinessError,
    NotebookDefinitionError,
    PairFamilyInputs,
    build_graph,
    build_graphs_for_floors,
    build_namespace,
    fixedb_keys_for,
    same_edges,
    build_raw_pairs,
    extract_definition_source,
    filter_family,
    graph_readiness,
    load_graph_definitions,
    require_canonical_inputs,
    select_family,
    verify_floor_equivalence,
)
from abacus_core.tuning.graph import DefinitionBlock

#: A valid ``policy_identity``; ``FoldWindow`` insists on a lowercase SHA-256.
POLICY = hashlib.sha256(b"tuning-graph-synthetic").hexdigest()

#: The columns ``run_granger_family`` emits, in order.
FAMILY_COLUMNS = (
    "fold_id",
    "h",
    "cause",
    "effect",
    "status",
    "n_obs",
    "df_resid",
    "reference",
    "stat_primary",
    "p_raw",
    "stat",
    "wald",
    "p_F",
    "stat_ols",
    "p_ols",
)


def synthetic_fold(rows: int, horizon: int, fold_id: int = 0) -> FoldWindow:
    """A hand-built fold whose training block is exactly ``rows`` months.

    The purge is ``horizon`` positions and the embargo one more, so
    ``last_label_eligible_origin`` returns ``train_end`` and every training row
    is a Granger row — the geometry the real folds use.
    """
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


def panel(rows: int, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    index = pd.period_range("1990-01", periods=rows, freq="M")
    return pd.DataFrame(columns, index=index)


def family_table(
    entries: tuple[tuple[str, str, str, float, float], ...],
    *,
    horizon: int = 1,
    fold_id: int = 0,
) -> pd.DataFrame:
    """A hand-built ``run_granger_family`` table: (cause, effect, status, df, p)."""
    records = []
    for cause, effect, status, df_resid, p_value in entries:
        tested = status == "tested"
        records.append(
            {
                "fold_id": fold_id,
                "h": horizon,
                "cause": cause,
                "effect": effect,
                "status": status,
                "n_obs": float(df_resid + 17) if np.isfinite(df_resid) else np.nan,
                "df_resid": float(df_resid),
                "reference": "ols",
                "stat_primary": 1.0 if tested else np.nan,
                "p_raw": p_value if tested else np.nan,
                "stat": 1.0 if tested else np.nan,
                "wald": 6.0 if tested else np.nan,
                "p_F": p_value if tested else np.nan,
                "stat_ols": 1.0 if tested else np.nan,
                "p_ols": p_value if tested else np.nan,
            }
        )
    return pd.DataFrame(records, columns=list(FAMILY_COLUMNS))


def complete_panel(rows: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A complete three-node panel: every pair has df 37 at h = 1."""
    rng = np.random.default_rng(7)
    index = pd.period_range("1990-01", periods=rows, freq="M")
    z = pd.DataFrame(
        {node: rng.standard_normal(rows) for node in ("A", "B", "C")}, index=index,
    )
    z["A"] = 0.8 * z["B"].shift(1).fillna(0.0) + 0.1 * rng.standard_normal(rows)
    return z.diff().fillna(0.0), z


def sparse_panel(rows: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Node B keeps 40 of 60 rows (df 17), node C only 20 (df -3).

    At h = 1 and p = 6 the first five rows are consumed by lags and the last by
    the forward label, so a complete panel of 60 rows leaves 54 observations and
    df = 54 - 17 = 37.  Dropping the first 20 rows of B leaves 34 and df 17;
    dropping the first 40 rows of C leaves 14 and df -3.
    """
    changes, standardized = complete_panel(rows)
    index = standardized.index
    standardized.loc[index[:20], "B"] = np.nan
    changes.loc[index[:20], "B"] = np.nan
    standardized.loc[index[:40], "C"] = np.nan
    changes.loc[index[:40], "C"] = np.nan
    return changes, standardized


class LoaderTests(unittest.TestCase):
    """The read-only definition loader: exact markers, nothing else executed."""

    def test_missing_marker_names_the_marker(self) -> None:
        source = "def present(x):\n    return x\n"
        block = DefinitionBlock("function", "absent", "def absent(x):")
        with self.assertRaises(NotebookDefinitionError) as caught:
            extract_definition_source(source, (block,))
        self.assertIn("def absent(x):", str(caught.exception))
        self.assertIn("missing", str(caught.exception))

    def test_non_unique_marker_is_refused(self) -> None:
        source = "def twice(x):\n    return x\n\n\ndef twice(x):\n    return x + 1\n"
        block = DefinitionBlock("function", "twice", "def twice(x):")
        with self.assertRaises(NotebookDefinitionError) as caught:
            extract_definition_source(source, (block,))
        message = str(caught.exception)
        self.assertIn("not unique", message)
        self.assertIn("[1, 5]", message)

    def test_constant_marker_must_match_the_whole_line(self) -> None:
        source = "BH_Q = 0.050\n"
        block = DefinitionBlock("constant", "BH_Q", "BH_Q = 0.05")
        with self.assertRaises(NotebookDefinitionError):
            extract_definition_source(source, (block,))

    def test_missing_export_file_is_refused(self) -> None:
        with self.assertRaises(NotebookDefinitionError) as caught:
            load_graph_definitions(Path("does-not-exist.py"))
        self.assertIn("does not exist", str(caught.exception))

    def test_only_the_targeted_block_is_executed(self) -> None:
        source = (
            "SENTINEL = 'the rest of the notebook must not run'\n"
            "\n"
            "\n"
            "def target(x):\n"
            "    return x * 2\n"
            "\n"
            "\n"
            "def bystander(x):\n"
            "    return SENTINEL\n"
        )
        block = DefinitionBlock("function", "target", "def target(x):")
        sources = extract_definition_source(source, (block,), filename="fake-export.py")
        self.assertEqual(len(sources), 1)
        self.assertNotIn("SENTINEL", sources[0].source)
        namespace = build_namespace(sources, floor=15)
        self.assertNotIn("SENTINEL", namespace)
        self.assertNotIn("bystander", namespace)
        self.assertEqual(namespace["target"](3), 6)
        self.assertEqual(namespace["MIN_DF_RESID"], 15)

    def test_real_export_loads_without_notebook_globals(self) -> None:
        definitions = load_graph_definitions()
        namespace = definitions.binding(15)
        for name in (
            "master_features_df",
            "GRANGER_RESULTS",
            "FINAL_EDGES",
            "EDGE_CACHE",
            "t312_fold_id",
            "nodes",
        ):
            self.assertNotIn(name, namespace)
        loaded = {block.name for block in GRAPH_BLOCK_MARKERS}
        self.assertTrue(loaded <= set(namespace))
        self.assertEqual(len(definitions.sources), len(GRAPH_BLOCK_MARKERS))

    def test_loaded_constants_match_the_registry(self) -> None:
        constants = load_graph_definitions().constants
        self.assertEqual(constants["GRANGER_P"], registry.GRANGER_LAG_COUNT)
        self.assertEqual(constants["FOURIER_K"], registry.FOURIER_ORDER)
        self.assertEqual(constants["BH_Q"], registry.BH_Q)
        self.assertEqual(constants["MIN_DF_RESID"], registry.INITIAL_DF_FLOOR)
        self.assertEqual(constants["MIN_CORR_OBS"], registry.FALLBACK_MIN_OBSERVATIONS)
        self.assertEqual(constants["SPEARMAN_LAG"], 1)
        self.assertEqual(constants["FIXEDB_DRAWS"], registry.FIXED_B_DRAWS)
        self.assertEqual(constants["_CAUSE_COLS"], (7, 8, 9, 10, 11, 12))

    def test_floor_is_injected_per_binding_without_touching_the_export(self) -> None:
        definitions = load_graph_definitions()
        self.assertEqual(definitions.constants["MIN_DF_RESID"], 30)
        self.assertEqual(definitions.binding(15)["MIN_DF_RESID"], 15)
        self.assertEqual(definitions.binding(30)["MIN_DF_RESID"], 30)
        with self.assertRaises(ContractViolation):
            definitions.binding(25)


class EligibilityTests(unittest.TestCase):
    """The floor changes eligibility and the family, nothing else."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    def test_the_permissive_floor_reads_fixedb_keys_a_higher_floor_never_sees(self) -> None:
        changes, standardized = sparse_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 3),
            horizon=3, nodes=("A", "B", "C"),
        )
        low = fixedb_keys_for(inputs, self.definitions, floor=15)
        high = fixedb_keys_for(inputs, self.definitions, floor=30)
        self.assertTrue(high <= low)
        self.assertTrue(low - high)
        refs = gp.FrozenRefs({key: np.zeros(1) for key in high})
        with self.assertRaisesRegex(KeyError, r"fixed-b key"):
            build_graphs_for_floors(inputs, self.definitions, ref_cache=refs)
        covered = gp.build_fixedb_refs(low, lambda n, L: np.zeros(4), 1, refs)
        records = build_graphs_for_floors(inputs, self.definitions, ref_cache=covered)
        self.assertEqual([record.floor for record in records], [15, 20, 30])

    def test_key_discovery_skips_an_h1_family_without_running_it(self) -> None:
        changes, standardized = sparse_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        with mock.patch.object(type(self.definitions), "run_family", side_effect=AssertionError("ran")):
            self.assertEqual(fixedb_keys_for(inputs, self.definitions), frozenset())

    def test_same_edges_ignores_order(self) -> None:
        self.assertTrue(same_edges((("B", "A"), ("A", "B")), (("A", "B"), ("B", "A"))))
        self.assertFalse(same_edges((("A", "B"),), (("B", "A"),)))

    def test_lowering_the_floor_admits_more_pairs(self) -> None:
        changes, standardized = sparse_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        records = build_graphs_for_floors(inputs, self.definitions)
        by_floor = {record.floor: record for record in records}
        self.assertEqual(by_floor[15].tested, (("A", "B"), ("B", "A")))
        self.assertEqual(by_floor[15].family_size, 2)
        self.assertEqual(by_floor[20].tested, ())
        self.assertEqual(by_floor[30].tested, ())
        self.assertGreater(by_floor[15].family_size, by_floor[20].family_size)

    def test_raising_the_floor_excludes_pairs_by_insufficient_df(self) -> None:
        changes, standardized = sparse_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        low, high = (
            select_family(
                build_raw_pairs(inputs, self.definitions).table,
                inputs,
                self.definitions,
                floor=floor,
            )
            for floor in (15, 30)
        )
        excluded = set(high.excluded_pairs("insufficient_df"))
        self.assertTrue(set(low.tested) <= excluded)
        for pair in low.tested:
            detail = next(
                item for item in high.excluded if (item.cause, item.effect) == pair
            )
            self.assertEqual(detail.reason, "insufficient_df")
            self.assertLess(detail.df_resid, 30)
            self.assertGreaterEqual(detail.df_resid, 15)

    def test_floor_30_tests_pairs_when_the_history_is_long_enough(self) -> None:
        changes, standardized = complete_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        records = build_graphs_for_floors(inputs, self.definitions)
        self.assertEqual({record.family_size for record in records}, {6})
        self.assertEqual(len(records[0].tested), 6)
        self.assertEqual(
            [record.tested for record in records],
            [records[0].tested] * len(records),
        )
        for record in records:
            self.assertEqual(record.excluded, ())

    def test_missing_history_is_reported_beside_the_status(self) -> None:
        changes, standardized = sparse_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        record = select_family(
            build_raw_pairs(inputs, self.definitions).table, inputs, self.definitions, floor=30,
        )
        short = {pair: item for pair in (("A", "B"), ("B", "A"))
                 for item in record.excluded if (item.cause, item.effect) == pair}
        for item in short.values():
            self.assertEqual(item.reason, "insufficient_df")
            self.assertEqual(item.df_resid, 17.0)
            self.assertEqual(item.missing_rows, 20)
            self.assertTrue(item.missing_history)
        empty = next(
            item for item in record.excluded if (item.cause, item.effect) == ("A", "C")
        )
        self.assertEqual(empty.missing_rows, 40)
        self.assertEqual(record.row_count, 60)

    def test_rank_deficient_design_is_excluded_not_admitted_by_a_floor(self) -> None:
        changes, standardized = complete_panel()
        # C is an exact copy of A in both panels, so the own-lag block and the
        # cause block of A <-> C are the same six columns: a singular design.
        standardized["C"] = standardized["A"]
        changes["C"] = changes["A"]
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        record = select_family(
            build_raw_pairs(inputs, self.definitions).table, inputs, self.definitions, floor=15,
        )
        self.assertEqual(
            set(record.excluded_pairs("rank_deficient")), {("A", "C"), ("C", "A")},
        )
        self.assertEqual(record.tested, (("A", "B"), ("B", "A"), ("B", "C"), ("C", "B")))
        self.assertEqual(record.family_size, 4)
        for item in record.excluded:
            self.assertGreaterEqual(item.df_resid, 15)
            self.assertFalse(item.missing_history)


class BhFamilyTests(unittest.TestCase):
    """BH is recomputed on the candidate's own family, never carried over."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()
        cls.changes, cls.standardized = complete_panel()
        cls.inputs = PairFamilyInputs(
            changes=cls.changes, standardized=cls.standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )

    def _table(self) -> pd.DataFrame:
        return family_table(
            (
                ("A", "B", "tested", 40.0, 0.01),
                ("A", "C", "tested", 18.0, 0.03),
                ("B", "A", "tested", 40.0, 0.04),
                ("C", "A", "tested", 17.0, 0.20),
            )
        )

    def test_bh_family_size_follows_the_floor(self) -> None:
        table = self._table()
        low = select_family(table, self.inputs, self.definitions, floor=15)
        high = select_family(table, self.inputs, self.definitions, floor=20)
        self.assertEqual(low.family_size, 4)
        self.assertEqual(high.family_size, 2)
        self.assertEqual(low.tested, (("A", "B"), ("A", "C"), ("B", "A"), ("C", "A")))
        self.assertEqual(high.tested, (("A", "B"), ("B", "A")))

    def test_adjusted_values_are_recomputed_for_the_smaller_family(self) -> None:
        table = self._table()
        low = select_family(table, self.inputs, self.definitions, floor=15)
        high = select_family(table, self.inputs, self.definitions, floor=20)
        # Hand-computed BH, q = 0.05.
        # m = 4, p sorted 0.01, 0.03, 0.04, 0.20:
        #   0.01*4/1 = 0.04; 0.03*4/2 = 0.06; 0.04*4/3 = 0.0533...; 0.20*4/4 = 0.20
        #   running minimum from the largest: 0.20, 0.0533, 0.0533, 0.04
        self.assertAlmostEqual(low.q_bh[("A", "B")], 0.04, places=12)
        self.assertAlmostEqual(low.q_bh[("A", "C")], 0.16 / 3.0, places=12)
        self.assertAlmostEqual(low.q_bh[("B", "A")], 0.16 / 3.0, places=12)
        self.assertAlmostEqual(low.q_bh[("C", "A")], 0.20, places=12)
        # m = 2, p 0.01 and 0.04: 0.01*2/1 = 0.02; 0.04*2/2 = 0.04.
        self.assertAlmostEqual(high.q_bh[("A", "B")], 0.02, places=12)
        self.assertAlmostEqual(high.q_bh[("B", "A")], 0.04, places=12)
        self.assertNotAlmostEqual(
            low.q_bh[("A", "B")], high.q_bh[("A", "B")], places=6,
        )

    def test_a_pair_that_survives_in_one_family_can_fail_in_another(self) -> None:
        # Same raw p-values, larger family.  At m = 2 the 0.04 pair clears
        # 0.04 <= 1 * 0.05; at m = 4 its adjusted value is 0.04 * 4 / 3 = 0.0533
        # and the step-up stops below it.
        low = select_family(self._table(), self.inputs, self.definitions, floor=15)
        high = select_family(self._table(), self.inputs, self.definitions, floor=20)
        self.assertIn(("B", "A"), high.raw_survivors)
        self.assertNotIn(("B", "A"), low.raw_survivors)
        self.assertIn(("A", "B"), low.raw_survivors)
        self.assertIn(("A", "B"), high.raw_survivors)

    def test_cached_then_filtered_equals_a_fresh_build(self) -> None:
        cache = build_raw_pairs(self.inputs, self.definitions)
        self.assertEqual(cache.floor, min(registry.DF_FLOORS))
        for floor in registry.DF_FLOORS:
            fresh = build_raw_pairs(self.inputs, self.definitions, floor=floor)
            pd.testing.assert_frame_equal(cache.filtered(floor), fresh.table)
        verify_floor_equivalence(self.inputs, self.definitions)

    def test_cached_record_matches_a_fresh_record(self) -> None:
        cached = build_graphs_for_floors(self.inputs, self.definitions)
        for record in cached:
            fresh = build_graph(self.inputs, self.definitions, floor=record.floor)
            self.assertEqual(record.record_digest, fresh.record_digest)
            self.assertEqual(record.final_edges, fresh.final_edges)


class FallbackTests(unittest.TestCase):
    """The fixed fallback: global trigger, one neighbour, its own 30-observation floor."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()

    @staticmethod
    def _cycle_panel(rows: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
        """C leads A leads B leads C at lag 1, so each effect has one clear cause."""
        rng = np.random.default_rng(23)
        index = pd.period_range("1990-01", periods=rows, freq="M")
        noise = lambda: 0.05 * rng.standard_normal(rows)  # noqa: E731
        c = rng.standard_normal(rows)
        a = np.empty(rows)
        b = np.empty(rows)
        a[0] = rng.standard_normal()
        b[0] = rng.standard_normal()
        for step in range(1, rows):
            a[step] = 0.95 * c[step - 1] + noise()[step]
            b[step] = 0.95 * a[step - 1] + noise()[step]
            c[step] = 0.95 * b[step - 1] + 0.05 * c[step]
        standardized = pd.DataFrame({"A": a, "B": b, "C": c}, index=index)
        return standardized.diff().fillna(0.0), standardized

    def _zero_survivor_table(self) -> pd.DataFrame:
        return family_table(
            (
                ("A", "B", "tested", 37.0, 0.90),
                ("A", "C", "tested", 37.0, 0.80),
                ("B", "A", "tested", 37.0, 0.70),
                ("B", "C", "tested", 37.0, 0.60),
                ("C", "A", "tested", 37.0, 0.50),
                ("C", "B", "tested", 37.0, 0.40),
            )
        )

    def test_fallback_triggers_only_on_zero_survivors(self) -> None:
        changes, standardized = self._cycle_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        record = select_family(
            self._zero_survivor_table(), inputs, self.definitions, floor=30,
        )
        self.assertEqual(record.raw_survivors, ())
        self.assertTrue(record.fallback)
        self.assertEqual(record.estimator, "correlation")
        self.assertEqual(record.lag_order, 1)
        self.assertEqual(record.fallback_edges, record.final_edges)

    def test_fallback_takes_one_lag_one_neighbour_per_effect(self) -> None:
        changes, standardized = self._cycle_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        record = select_family(
            self._zero_survivor_table(), inputs, self.definitions, floor=15,
        )
        # Transcribed from the fixture: C -> A, A -> B, B -> C, each at lag 1.
        self.assertEqual(record.final_edges, (("C", "A"), ("A", "B"), ("B", "C")))
        effects = [effect for _cause, effect in record.final_edges]
        self.assertEqual(sorted(effects), ["A", "B", "C"])
        self.assertEqual(len(effects), len(set(effects)))

    def test_two_floors_that_fall_back_produce_the_same_graph(self) -> None:
        changes, standardized = self._cycle_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        table = self._zero_survivor_table()
        low = select_family(table, inputs, self.definitions, floor=20)
        high = select_family(table, inputs, self.definitions, floor=30)
        self.assertTrue(low.fallback and high.fallback)
        self.assertEqual(low.fallback_edges, high.fallback_edges)
        self.assertEqual(low.final_edges, high.final_edges)
        self.assertEqual(low.final_edges_digest, high.final_edges_digest)
        self.assertNotEqual(low.record_digest, high.record_digest)

    def test_thirty_observation_minimum_is_independent_of_the_granger_floor(self) -> None:
        rows = 60
        index = pd.period_range("1990-01", periods=rows, freq="M")
        rng = np.random.default_rng(31)
        standardized = pd.DataFrame(
            {"A": rng.standard_normal(rows), "E": rng.standard_normal(rows),
             "F": rng.standard_normal(rows)},
            index=index,
        )
        # A fallback pair reads the cause one month before the effect, so an
        # effect that survives to row 31 keeps 60 - 31 = 29 complete pairs and
        # one that survives to row 30 keeps exactly 30.
        standardized.loc[index[:31], "E"] = np.nan
        standardized.loc[index[:30], "F"] = np.nan
        changes = standardized.diff().fillna(0.0)
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(rows, 1),
            horizon=1, nodes=("A", "E", "F"),
        )
        table = family_table(
            (
                ("A", "E", "tested", 37.0, 0.90),
                ("A", "F", "tested", 37.0, 0.90),
                ("E", "A", "tested", 37.0, 0.90),
                ("E", "F", "tested", 37.0, 0.90),
                ("F", "A", "tested", 37.0, 0.90),
                ("F", "E", "tested", 37.0, 0.90),
            )
        )
        for floor in registry.DF_FLOORS:
            record = select_family(table, inputs, self.definitions, floor=floor)
            self.assertTrue(record.fallback)
            self.assertEqual(record.final_edges, (("A", "F"),))
            self.assertNotIn("E", [effect for _cause, effect in record.final_edges])

    def test_fallback_can_be_empty_when_no_pair_clears_thirty_observations(self) -> None:
        rows = 60
        index = pd.period_range("1990-01", periods=rows, freq="M")
        rng = np.random.default_rng(37)
        standardized = pd.DataFrame(
            {"A": rng.standard_normal(rows), "B": rng.standard_normal(rows)}, index=index,
        )
        standardized.loc[index[:32], "B"] = np.nan
        changes = standardized.diff().fillna(0.0)
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(rows, 1),
            horizon=1, nodes=("A", "B"),
        )
        table = family_table(
            (("A", "B", "tested", 37.0, 0.90), ("B", "A", "tested", 37.0, 0.90)),
        )
        record = select_family(table, inputs, self.definitions, floor=30)
        self.assertTrue(record.fallback)
        self.assertEqual(record.fallback_edges, ())
        self.assertEqual(record.final_edges, ())
        self.assertEqual(record.n_bh, 0)
        self.assertEqual(record.estimator, "correlation")


class AuditRecordTests(unittest.TestCase):
    """The per-configuration record spec A.3.3 requires, and its digest."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()
        cls.changes, cls.standardized = sparse_panel()
        cls.inputs = PairFamilyInputs(
            changes=cls.changes, standardized=cls.standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )

    def test_record_is_json_serialisable_and_complete(self) -> None:
        record = build_graph(self.inputs, self.definitions, floor=15)
        payload = record.to_dict()
        text = json.dumps(payload, sort_keys=True)
        self.assertEqual(json.loads(text)["floor"], 15)
        self.assertEqual(payload["schema"], "abacus-tuning-graph-record-v1")
        for key in (
            "candidates",
            "tested",
            "excluded",
            "family_size",
            "p_raw",
            "q_bh",
            "raw_survivors",
            "fallback",
            "fallback_edges",
            "final_edges",
            "cpi_in_degree",
            "isolated_nodes",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["family_size"], 2)
        self.assertEqual(payload["tested"], [["A", "B"], ["B", "A"]])
        self.assertEqual(record.n_bh, len(record.raw_survivors))

    def test_record_digest_is_stable_and_floor_sensitive(self) -> None:
        first = build_graph(self.inputs, self.definitions, floor=15)
        second = build_graph(self.inputs, self.definitions, floor=15)
        third = build_graph(self.inputs, self.definitions, floor=30)
        self.assertEqual(first.record_digest, second.record_digest)
        self.assertNotEqual(first.record_digest, third.record_digest)
        self.assertEqual(len(first.record_digest), 64)

    def test_isolated_nodes_and_cpi_in_degree_are_reported(self) -> None:
        record = build_graph(self.inputs, self.definitions, floor=30)
        self.assertTrue(record.fallback)
        self.assertEqual(record.cpi_in_degree, 0)
        incident = {node for edge in record.final_edges for node in edge}
        self.assertEqual(
            record.isolated_nodes, tuple(node for node in ("A", "B", "C") if node not in incident),
        )
        self.assertIn("C", record.isolated_nodes)


class ReadinessTests(unittest.TestCase):
    """A missing prerequisite is refused, never replaced by a stand-in graph."""

    def test_canonical_inputs_are_refused_when_absent(self) -> None:
        with self.assertRaises(GraphReadinessError) as caught:
            require_canonical_inputs(None)
        message = str(caught.exception)
        self.assertIn("PR #201", message)
        for reason in CANONICAL_PREREQUISITES:
            self.assertIn(reason, message)

    def test_readiness_reports_every_blocking_reason(self) -> None:
        readiness = graph_readiness()
        self.assertEqual(readiness.state, "blocked")
        self.assertEqual(readiness.reasons, CANONICAL_PREREQUISITES)
        changes, standardized = complete_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        self.assertEqual(graph_readiness(inputs).state, "ready")
        self.assertIs(require_canonical_inputs(inputs), inputs)


class InputContractTests(unittest.TestCase):
    """The adapter refuses inputs it cannot key a cache or a family on."""

    def test_horizon_must_be_an_approved_horizon(self) -> None:
        changes, standardized = complete_panel()
        with self.assertRaises(ContractViolation):
            PairFamilyInputs(
                changes=changes, standardized=standardized, fold=synthetic_fold(60, 2),
                horizon=2, nodes=("A", "B", "C"),
            )

    def test_nodes_must_be_present_and_unique(self) -> None:
        changes, standardized = complete_panel()
        with self.assertRaises(ContractViolation):
            PairFamilyInputs(
                changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
                horizon=1, nodes=("A", "A", "B"),
            )
        with self.assertRaises(ContractViolation):
            PairFamilyInputs(
                changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
                horizon=1, nodes=("A", "B", "Z"),
            )

    def test_index_must_be_monthly_periods(self) -> None:
        changes, standardized = complete_panel()
        with self.assertRaises(ContractViolation):
            PairFamilyInputs(
                changes=changes.reset_index(drop=True),
                standardized=standardized,
                fold=synthetic_fold(60, 1),
                horizon=1,
                nodes=("A", "B", "C"),
            )

    def test_unapproved_floor_is_refused(self) -> None:
        changes, standardized = complete_panel()
        inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )
        with self.assertRaises(ContractViolation):
            filter_family(family_table((("A", "B", "tested", 40.0, 0.01),)), 25)
        with self.assertRaises(ContractViolation):
            build_graph(inputs, load_graph_definitions(), floor=25)


class WorkerTransportTests(unittest.TestCase):
    """A built record must survive the worker transport, not only exist in-process.

    ``graph_parallel.parallel_map`` pickles every worker's result back to the
    parent, and the bundle build fans out with one worker per ``(horizon, fold)``.
    The record's ``p_raw`` and ``q_bh`` are ``MappingProxyType``, which is not
    picklable, so a build that succeeds with one worker used to raise
    ``TypeError: cannot pickle 'mappingproxy' object`` on any machine with more.
    The default worker count is CPUs - 1, so that was the common case.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.definitions = load_graph_definitions()
        changes, standardized = complete_panel()
        cls.inputs = PairFamilyInputs(
            changes=changes, standardized=standardized, fold=synthetic_fold(60, 1),
            horizon=1, nodes=("A", "B", "C"),
        )

    def test_a_record_survives_a_round_trip_through_pickle(self) -> None:
        record = build_graphs_for_floors(self.inputs, self.definitions)[0]
        back = pickle.loads(pickle.dumps(record))
        self.assertEqual(back.to_dict(), record.to_dict())
        self.assertEqual(back.record_digest, record.record_digest)
        self.assertEqual(back.final_edges_digest, record.final_edges_digest)

    def test_the_mappings_are_still_immutable_after_the_round_trip(self) -> None:
        record = pickle.loads(pickle.dumps(build_graphs_for_floors(self.inputs, self.definitions)[0]))
        with self.assertRaises(TypeError):
            record.p_raw[("A", "B")] = 0.5        # type: ignore[index]

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(),
        "graph_parallel.map_forked needs the fork start method",
    )
    def test_two_workers_return_the_same_records_as_one(self) -> None:
        """The handoff the bundle build actually makes: fan out, pickle back, compare."""
        def build(_: int):
            return build_graphs_for_floors(self.inputs, self.definitions)

        serial = build(0)
        forked = gp.parallel_map(build, [0], 2)[0]
        self.assertEqual([record.to_dict() for record in forked],
                         [record.to_dict() for record in serial])
        self.assertEqual([record.record_digest for record in forked],
                         [record.record_digest for record in serial])

if __name__ == "__main__":
    unittest.main(verbosity=2)
