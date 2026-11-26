"""D-092: the canonical validation-input bundle, its manifest and the freeze graph check.

What is checked here and nowhere else:

* a bundle round-trips - ``CanonicalInputs`` written and read back agrees on the folds,
  the grid, the node order, the frames, the histories and every graph's edges;
* the manifest is the authority - a mutated payload file, a mutated digest, a missing
  file and a missing manifest each raise and name what is wrong, before any value is
  interpreted;
* ``graph_digest_for`` aggregates the way D-092 registers, so a change to one fold's
  graph moves the cell's digest and a change to a different floor does not;
* ``verify_freeze_graphs`` refuses a freeze whose ``GraphProvenance`` disagrees, and
  names the horizon, the floor and both digests.

The data is the synthetic provider's and says so in its name: nothing here reads a
canonical history or claims a forecast result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from abacus_core.tuning.bundle import (
    ASOF_FRAMES,
    GRAPHS,
    INDEX,
    LEVELS,
    MANIFEST,
    BundleError,
    code_digest,
    fold_graph_from_record,
    fold_set_digest,
    graph_digest_for,
    load_bundle,
    verify_freeze_graphs,
    INDEX,
    MANIFEST,
    write_bundle,
)
from abacus_core.tuning.freeze import (
    FreezeRecord,
    GraphProvenance,
    synthetic_test_freeze,
)
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID, SearchPlan, round_fold_ids
from abacus_core.tuning.protocol import Cell
from abacus_core.experiment_contracts import ContractViolation, EdgeSet
from abacus_core.model.fold_fit import FoldGraph
from abacus_core.model.edges import build_edge_index
from abacus_core.tuning.graph import GraphRecord
from abacus_core.tuning.providers import CanonicalInputs, SyntheticProvider, canonical_provider
from abacus_core.tuning.runner import ProviderStagedRunner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def graph_record(
    horizon: int,
    fold_id: int,
    floor: int,
    *,
    nodes: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
) -> GraphRecord:
    """One graph record describing exactly ``edges`` over ``nodes``.

    The bundle now refuses a graph whose tensors are not the edges its record names,
    so a fixture record has to describe the graph it is written beside.
    """
    return GraphRecord(
        floor=floor,
        fold_id=fold_id,
        horizon=horizon,
        reference="synthetic",
        row_count=12,
        node_set=nodes,
        candidates=edges,
        tested=edges,
        excluded=(),
        family_size=len(edges),
        p_raw={pair: 0.01 for pair in edges},
        q_bh={pair: 0.05 for pair in edges},
        raw_survivors=edges,
        n_by=len(edges),
        n_bh_F=len(edges),
        fallback=False,
        fallback_edges=(),
        final_edges=edges,
        estimator="ols",
        lag_order=1,
        cpi_in_degree=sum(1 for _source, target in edges if target == nodes[0]),
        isolated_nodes=(),
    )


def provider() -> SyntheticProvider:
    return SyntheticProvider(periods=60, train_months=36, horizons=(1,))


def pairs_of(graph: FoldGraph, nodes: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """The graph's edges as node-name pairs, the way a record states them."""
    return tuple((nodes[source], nodes[target]) for source, target in graph.edge_index.t().tolist())


def records_for(inputs: CanonicalInputs) -> tuple[GraphRecord, ...]:
    """One record per graph, describing the edges that graph actually carries."""
    nodes = tuple(inputs.node_ids)
    return tuple(
        graph_record(horizon, fold_id, floor, nodes=nodes, edges=pairs_of(inputs.graphs[(horizon, fold_id, floor)], nodes))
        for horizon, fold_id, floor in sorted(inputs.graphs)
    )


class RoundTripTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic = provider()
        self.inputs = self.synthetic.canonical_inputs
        self.records = records_for(self.inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "bundle"

    def write(
        self,
        code_commit: str = COMMIT,
        project_root: Path = PROJECT_ROOT,
        environment: Mapping[str, object] | None = None,
    ) -> str:
        return write_bundle(
            self.inputs,
            self.records,
            self.bundle,
            code_commit=code_commit,
            project_root=project_root,
            environment=environment,
        )

    def test_a_bundle_round_trips(self) -> None:
        self.write()
        loaded = load_bundle(self.bundle)
        rebuilt = loaded.inputs

        self.assertEqual(tuple(rebuilt.node_ids), tuple(self.inputs.node_ids))
        self.assertEqual(tuple(rebuilt.target_nodes), tuple(self.inputs.target_nodes))
        self.assertEqual(tuple(rebuilt.seasonal_nodes), tuple(self.inputs.seasonal_nodes))
        self.assertEqual(rebuilt.lag_months, self.inputs.lag_months)
        self.assertTrue(rebuilt.levels.index.equals(self.inputs.levels.index))
        np.testing.assert_array_equal(
            rebuilt.levels.to_numpy(), self.inputs.levels.to_numpy()
        )
        self.assertEqual(sorted(rebuilt.folds), sorted(self.inputs.folds))
        for horizon in self.inputs.folds:
            original = self.inputs.folds[horizon]
            back = rebuilt.folds[horizon]
            self.assertEqual(len(back), len(original))
            for left, right in zip(original, back):
                self.assertEqual(left.fold_id, right.fold_id)
                self.assertEqual(left.train_positions, right.train_positions)
                self.assertEqual(left.test_positions, right.test_positions)
                self.assertEqual(left.month_ends, right.month_ends)
                self.assertEqual(left.policy_identity, right.policy_identity)
                self.assertEqual(left.test_start, right.test_start)

        self.assertEqual(sorted(rebuilt.asof_frames), sorted(self.inputs.asof_frames))
        for position in self.inputs.asof_frames:
            np.testing.assert_array_equal(
                rebuilt.asof_frames[position].to_numpy(),
                self.inputs.asof_frames[position].to_numpy(),
            )
        self.assertEqual(sorted(rebuilt.cpi_histories), sorted(self.inputs.cpi_histories))
        for position in self.inputs.cpi_histories:
            np.testing.assert_array_equal(
                rebuilt.cpi_histories[position].to_numpy(),
                self.inputs.cpi_histories[position].to_numpy(),
            )

        self.assertEqual(sorted(rebuilt.graphs), sorted(self.inputs.graphs))
        for key, fold_graph in self.inputs.graphs.items():
            restored = rebuilt.graphs[key]
            self.assertEqual(restored.df_floor, fold_graph.df_floor)
            np.testing.assert_array_equal(
                restored.edge_index.numpy(), fold_graph.edge_index.numpy()
            )
            np.testing.assert_array_equal(
                restored.edge_type.numpy(), fold_graph.edge_type.numpy()
            )

        self.assertEqual(tuple(rebuilt.label_known_at), tuple(self.inputs.label_known_at))
        # ``label_bound`` is recorded as a timestamp, so compare the month it names:
        # ``aux_labels._bound_period`` normalises either form to the same ``Period``.
        self.assertEqual(
            pd.Timestamp(str(rebuilt.label_bound)).to_period("M"),
            pd.Timestamp(str(self.inputs.label_bound)).to_period("M"),
        )
        self.assertEqual(sorted(rebuilt.component_histories), sorted(self.inputs.component_histories))
        for position, components in self.inputs.component_histories.items():
            self.assertEqual(sorted(rebuilt.component_histories[position]), sorted(components))
            for node, series in components.items():
                np.testing.assert_array_equal(
                    rebuilt.component_histories[position][node].to_numpy(),
                    series.to_numpy(),
                )

    def test_the_proxy_metadata_round_trips(self) -> None:
        oldest = self.inputs.levels.copy()
        proxies = self.inputs.node_ids[:2]
        vintage = {name: pd.Timestamp("2001-01-31") for name in proxies}
        self.inputs = replace(
            self.inputs,
            proxy_nodes=proxies,
            proxy_first_vintage=vintage,
            proxy_oldest_levels=oldest,
        )
        self.write()
        rebuilt = load_bundle(self.bundle).inputs
        self.assertEqual(tuple(rebuilt.proxy_nodes), proxies)
        self.assertEqual(dict(rebuilt.proxy_first_vintage or {}), vintage)
        self.assertIsNotNone(rebuilt.proxy_oldest_levels)
        assert rebuilt.proxy_oldest_levels is not None
        self.assertTrue(rebuilt.proxy_oldest_levels.index.equals(oldest.index))
        np.testing.assert_array_equal(
            rebuilt.proxy_oldest_levels.to_numpy(), oldest.to_numpy()
        )

    def test_the_fold_set_digest_survives_the_round_trip(self) -> None:
        self.write()
        loaded = load_bundle(self.bundle)
        self.assertEqual(fold_set_digest(loaded.inputs), loaded.manifest.fold_set_digest)
        self.assertEqual(
            loaded.manifest.fold_set_digest, fold_set_digest(self.inputs)
        )

    def test_a_graph_its_record_does_not_name_is_refused(self) -> None:
        """The digest attests to the record's edges, so the tensors must be those edges."""
        key = (1, 0, 30)
        graph = self.inputs.graphs[key]
        trimmed = FoldGraph(
            edge_index=graph.edge_index[:, :-1],
            edge_type=graph.edge_type[:-1],
            df_floor=30,
        )
        drifted = replace(self.inputs, graphs={**self.inputs.graphs, key: trimmed})
        with self.assertRaisesRegex(BundleError, "does not carry the edges its record names"):
            write_bundle(
                drifted,
                self.records,
                self.bundle,
                code_commit=COMMIT,
                project_root=PROJECT_ROOT,
            )

    def test_the_manifest_records_the_counts_and_the_code(self) -> None:
        self.write()
        loaded = load_bundle(self.bundle)
        self.assertEqual(loaded.manifest.counts["graphs"], len(self.inputs.graphs))
        self.assertEqual(
            loaded.manifest.counts["folds"],
            sum(len(windows) for windows in self.inputs.folds.values()),
        )
        self.assertEqual(loaded.manifest.code_digest, code_digest(PROJECT_ROOT))
        self.assertEqual(loaded.manifest.code_commit, COMMIT)
        self.assertTrue(loaded.manifest.generated_at_utc.endswith("Z"))

    def test_the_environment_record_round_trips(self) -> None:
        environment = {"graph_workers": 4, "device": "cpu", "machine": "x86_64"}
        self.write(environment=environment)
        self.assertEqual(dict(load_bundle(self.bundle).manifest.environment or {}), environment)

    def test_a_bundle_without_an_environment_records_none(self) -> None:
        self.write()
        self.assertIsNone(load_bundle(self.bundle).manifest.environment)

    def test_an_existing_root_is_refused(self) -> None:
        self.write()
        with self.assertRaisesRegex(BundleError, "already exists"):
            self.write()


class ManifestAuthorityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic = provider()
        self.inputs = self.synthetic.canonical_inputs
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "bundle"
        write_bundle(
            self.inputs,
            records_for(self.inputs),
            self.bundle,
            code_commit=COMMIT,
            project_root=PROJECT_ROOT,
        )

    def test_a_mutated_payload_file_is_refused_by_name(self) -> None:
        target = self.bundle / LEVELS
        values = np.load(target)
        values[0, 0] = values[0, 0] + 1.0
        np.save(target, values)
        with self.assertRaisesRegex(BundleError, LEVELS):
            load_bundle(self.bundle)

    def test_a_mutated_graph_file_is_refused_by_name(self) -> None:
        target = self.bundle / GRAPHS
        with np.load(target) as arrays:
            payload = {name: arrays[name] for name in arrays.files}
        first = sorted(payload)[0]
        payload[first] = payload[first] + 1
        with target.open("wb") as handle:
            np.savez(handle, **payload)
        with self.assertRaisesRegex(BundleError, GRAPHS):
            load_bundle(self.bundle)

    def test_a_missing_payload_file_is_refused(self) -> None:
        (self.bundle / ASOF_FRAMES).unlink()
        with self.assertRaisesRegex(BundleError, ASOF_FRAMES):
            load_bundle(self.bundle)

    def test_a_missing_manifest_is_refused(self) -> None:
        (self.bundle / MANIFEST).unlink()
        with self.assertRaisesRegex(BundleError, "not a finished bundle"):
            load_bundle(self.bundle)

    def test_a_mutated_manifest_digest_is_refused(self) -> None:
        document = json.loads((self.bundle / MANIFEST).read_bytes())
        document["content_digest"] = "0" * 64
        (self.bundle / MANIFEST).write_bytes(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        )
        with self.assertRaisesRegex(BundleError, "content_digest"):
            load_bundle(self.bundle)

    def test_a_mutated_index_is_refused(self) -> None:
        document = json.loads((self.bundle / INDEX).read_bytes())
        document["lag_months"] = document["lag_months"] + 1
        (self.bundle / INDEX).write_bytes(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        )
        with self.assertRaisesRegex(BundleError, INDEX):
            load_bundle(self.bundle)

    def test_an_unknown_schema_is_refused(self) -> None:
        document = json.loads((self.bundle / MANIFEST).read_bytes())
        document["schema"] = "something-else"
        (self.bundle / MANIFEST).write_bytes(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        )
        with self.assertRaisesRegex(BundleError, "schema"):
            load_bundle(self.bundle)


class ColumnOrderTests(unittest.TestCase):
    """The frames travel as bare arrays, so the writer must pin the column order.

    ``CanonicalInputs`` validates the level columns by name, not by position, and the
    loader rebuilds every frame with ``columns=node_ids``.  A named frame in another
    order therefore round-tripped to a digest-valid bundle whose values sat under the
    wrong names -- the CPI level read back as another series'.
    """

    def setUp(self) -> None:
        self.synthetic = provider()
        self.inputs = self.synthetic.canonical_inputs
        self.records = records_for(self.inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def _write(self, inputs):
        return write_bundle(
            inputs, self.records, self.root / "bundle",
            code_commit=COMMIT, project_root=PROJECT_ROOT,
        )

    def test_a_reordered_levels_frame_is_refused(self) -> None:
        reordered = replace(
            self.inputs,
            levels=self.inputs.levels[list(reversed(list(self.inputs.levels.columns)))],
        )
        with self.assertRaisesRegex(BundleError, "levels.npy columns are not node_ids in order"):
            self._write(reordered)

    def test_a_reordered_asof_frame_is_refused(self) -> None:
        position = next(iter(self.inputs.asof_frames))
        frames = dict(self.inputs.asof_frames)
        frames[position] = frames[position][list(reversed(list(frames[position].columns)))]
        with self.assertRaisesRegex(BundleError, "asof_frames"):
            self._write(replace(self.inputs, asof_frames=frames))

    def test_the_committed_order_round_trips_by_name(self) -> None:
        self._write(self.inputs)
        loaded = load_bundle(self.root / "bundle").inputs
        pd.testing.assert_frame_equal(loaded.levels, self.inputs.levels)


class GraphRecordCoverageTests(unittest.TestCase):
    def test_records_that_do_not_cover_the_graphs_are_refused(self) -> None:
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        records = records_for(inputs)[:-1]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(BundleError, "do not cover"):
                write_bundle(
                    inputs,
                    records,
                    Path(directory) / "bundle",
                    code_commit=COMMIT,
                    project_root=PROJECT_ROOT,
                )

    def test_a_duplicated_record_is_refused(self) -> None:
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        records = records_for(inputs)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(BundleError, "two graph records"):
                write_bundle(
                    inputs,
                    records + (records[0],),
                    Path(directory) / "bundle",
                    code_commit=COMMIT,
                    project_root=PROJECT_ROOT,
                )

    def test_an_empty_commit_is_refused(self) -> None:
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(BundleError, "code_commit"):
                write_bundle(
                    inputs,
                    records_for(inputs),
                    Path(directory) / "bundle",
                    code_commit="",
                    project_root=PROJECT_ROOT,
                )


class GraphDigestTests(unittest.TestCase):
    """D-092: one cell's digest aggregates the horizon's per-fold digests."""

    def write(
        self, directory: Path, records: tuple[GraphRecord, ...], inputs: CanonicalInputs
    ) -> Path:
        bundle = directory / "bundle"
        write_bundle(
            inputs, records, bundle, code_commit=COMMIT, project_root=PROJECT_ROOT
        )
        return bundle

    def test_the_digest_covers_every_fold_at_the_floor(self) -> None:
        synthetic = SyntheticProvider(
            periods=60, train_months=36, horizons=(1,), folds_per_horizon=2
        )
        inputs = synthetic.canonical_inputs
        records = records_for(inputs)
        with tempfile.TemporaryDirectory() as directory:
            bundle = load_bundle(self.write(Path(directory), records, inputs))
            self.assertGreater(len({key[1] for key in bundle.graph_digests}), 1)
            digest = graph_digest_for(bundle, 1, 30, "final_digest")
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_one_fold_changing_moves_the_cell_digest(self) -> None:
        synthetic = SyntheticProvider(
            periods=60, train_months=36, horizons=(1,), folds_per_horizon=2
        )
        inputs = synthetic.canonical_inputs
        key = (1, 1, 30)
        graph = inputs.graphs[key]
        # Drop one edge from fold 1's floor-30 graph, and describe the trimmed graph in
        # the record beside it: the bundle refuses a graph its record does not name.
        trimmed = FoldGraph(
            edge_index=graph.edge_index[:, :-1],
            edge_type=graph.edge_type[:-1],
            df_floor=30,
        )
        changed_inputs = replace(inputs, graphs={**inputs.graphs, key: trimmed})
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            left = load_bundle(self.write(Path(first), records_for(inputs), inputs))
            right = load_bundle(
                self.write(Path(second), records_for(changed_inputs), changed_inputs)
            )
            self.assertNotEqual(
                graph_digest_for(left, 1, 30, "final_digest"),
                graph_digest_for(right, 1, 30, "final_digest"),
            )
            # A different floor is a different graph, so its digest is untouched.
            self.assertEqual(
                graph_digest_for(left, 1, 20, "final_digest"),
                graph_digest_for(right, 1, 20, "final_digest"),
            )

    def test_an_unknown_kind_is_refused(self) -> None:
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        with tempfile.TemporaryDirectory() as directory:
            bundle = load_bundle(self.write(Path(directory), records_for(inputs), inputs))
            with self.assertRaisesRegex(BundleError, "digest kind"):
                graph_digest_for(bundle, 1, 30, "not_a_kind")

    def test_a_horizon_the_bundle_lacks_is_refused(self) -> None:
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        with tempfile.TemporaryDirectory() as directory:
            bundle = load_bundle(self.write(Path(directory), records_for(inputs), inputs))
            with self.assertRaisesRegex(BundleError, "no graph for horizon"):
                graph_digest_for(bundle, 6, 30, "final_digest")


class FreezeGraphTests(unittest.TestCase):
    """``verify_freeze_graphs`` is the check #202 records as not yet possible.

    The record comes from ``synthetic_test_freeze``, so the policy, registry digest and
    plan are the real approved ones and only the graph digests are substituted with the
    bundle's own. ``verify_freeze_graphs`` never calls ``require_frozen``, so a test-only
    record is the right fixture here: the question is whether the graphs agree, not
    whether the freeze is real.
    """

    def setUp(self) -> None:
        self.synthetic = provider()
        self.inputs = self.synthetic.canonical_inputs
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_bundle(
            self.inputs,
            records_for(self.inputs),
            self.root / "bundle",
            code_commit=COMMIT,
            project_root=PROJECT_ROOT,
        )
        self.bundle = load_bundle(self.root / "bundle")
        self.record = synthetic_test_freeze(cells=(Cell(horizon=1, supervision="cpi_only"),))

    def _matching(self) -> FreezeRecord:
        cells = []
        for cell in self.record.cells:
            floor = int(cell.selected.df_floor)
            provenance = GraphProvenance(
                df_floor=floor,
                candidate_digest=graph_digest_for(self.bundle, 1, floor, "candidate_digest"),
                raw_digest=graph_digest_for(self.bundle, 1, floor, "raw_digest"),
                final_digest=graph_digest_for(self.bundle, 1, floor, "final_digest"),
                fallback_used=False,
                fallback_rule="lag-1-spearman",
                fallback_min_observations=30,
            )
            cells.append(replace(cell, graph=provenance))
        return replace(self.record, cells=tuple(cells))

    def test_a_matching_freeze_passes(self) -> None:
        verify_freeze_graphs(self.bundle, self._matching())

    def test_a_mismatched_digest_is_refused_naming_the_kind(self) -> None:
        matching = self._matching()
        cell = matching.cells[0]
        broken = replace(cell, graph=replace(cell.graph, final_digest="0" * 64))
        with self.assertRaisesRegex(BundleError, "final_digest"):
            verify_freeze_graphs(self.bundle, replace(matching, cells=(broken,)))

    def test_each_of_the_three_digests_is_checked(self) -> None:
        matching = self._matching()
        cell = matching.cells[0]
        for kind in ("candidate_digest", "raw_digest", "final_digest"):
            with self.subTest(kind=kind):
                provenance = replace(cell.graph)
                object.__setattr__(provenance, kind, "0" * 64)
                broken = replace(cell, graph=provenance)
                with self.assertRaisesRegex(BundleError, kind):
                    verify_freeze_graphs(self.bundle, replace(matching, cells=(broken,)))

    def test_a_provenance_floor_that_disagrees_with_the_cell_is_refused(self) -> None:
        matching = self._matching()
        cell = matching.cells[0]
        other = 15 if int(cell.selected.df_floor) != 15 else 20
        # ``CellFreeze`` forbids this state, so reach it the way a hand-edited or
        # partly-decoded freeze could: bypass the invariant to prove the verifier
        # re-checks the floor instead of trusting the cell it was handed.
        provenance = replace(cell.graph)
        object.__setattr__(provenance, "df_floor", other)
        broken = replace(cell)
        object.__setattr__(broken, "graph", provenance)
        with self.assertRaisesRegex(BundleError, "graph provenance records floor"):
            verify_freeze_graphs(self.bundle, replace(matching, cells=(broken,)))

    def test_a_cell_the_bundle_cannot_answer_is_refused(self) -> None:
        matching = self._matching()
        cell = matching.cells[0]
        # Same floor on both sides, but a horizon the bundle holds no graph for.
        broken = replace(cell, cell=Cell(horizon=6, supervision="cpi_only"))
        with self.assertRaisesRegex(BundleError, "no graph for horizon 6"):
            verify_freeze_graphs(self.bundle, replace(matching, cells=(broken,)))


class FoldGraphTests(unittest.TestCase):
    """``fold_graph_from_record`` is the only bridge from a record to the engine's graph.

    The engine never sees weights, so the check that matters is that the tensors are
    exactly what ``build_edge_index`` makes for the same edges.
    """

    def setUp(self) -> None:
        self.inputs = provider().canonical_inputs
        self.nodes = tuple(self.inputs.node_ids)
        self.fold = self.inputs.folds[1][0]
        self.edges = (("PAYNSA", "UNRATE"), ("CPILFENS", "CPIAUCNS"))

    def record(
        self,
        edges: tuple[tuple[str, str], ...],
        *,
        nodes: tuple[str, ...] | None = None,
        floor: int = 30,
    ) -> GraphRecord:
        node_set = self.nodes if nodes is None else nodes
        return GraphRecord(
            floor=floor,
            fold_id=self.fold.fold_id,
            horizon=1,
            reference="synthetic",
            row_count=12,
            node_set=node_set,
            candidates=edges,
            tested=edges,
            excluded=(),
            family_size=len(edges),
            p_raw={pair: 0.01 for pair in edges},
            q_bh={pair: 0.05 for pair in edges},
            raw_survivors=edges,
            n_by=len(edges),
            n_bh_F=len(edges),
            fallback=False,
            fallback_edges=(),
            final_edges=edges,
            estimator="granger",
            lag_order=1,
            cpi_in_degree=1,
            isolated_nodes=(),
        )

    def edgeset(self, edges: tuple[tuple[str, str], ...]) -> EdgeSet:
        return EdgeSet(
            fold=self.fold,
            edges=edges,
            estimator="granger",
            arm="arm1",
            lag_order=1,
            estimation_start=self.fold.train_start,
            estimation_end=self.fold.train_end,
            horizon=1,
        )

    def test_it_matches_build_edge_index(self) -> None:
        record = self.record(self.edges)
        built = build_edge_index(self.edgeset(self.edges), self.nodes)
        graph = fold_graph_from_record(record, self.nodes)
        self.assertEqual(graph.edge_index.tolist(), built.edge_index.tolist())
        self.assertEqual(graph.edge_type.tolist(), built.edge_type.tolist())
        self.assertEqual(graph.df_floor, 30)

    def test_the_record_order_does_not_reach_the_tensors(self) -> None:
        forward = fold_graph_from_record(self.record(self.edges), self.nodes)
        backward = fold_graph_from_record(self.record(tuple(reversed(self.edges))), self.nodes)
        self.assertEqual(forward.edge_index.tolist(), backward.edge_index.tolist())
        self.assertEqual(forward.edge_type.tolist(), backward.edge_type.tolist())

    def test_an_empty_graph_keeps_its_shape(self) -> None:
        graph = fold_graph_from_record(self.record(()), self.nodes)
        self.assertEqual(tuple(graph.edge_index.shape), (2, 0))
        self.assertEqual(tuple(graph.edge_type.shape), (0,))

    def test_it_carries_the_record_digest(self) -> None:
        """The label alone cannot tell one fold's floor-30 graph from another's."""
        record = self.record(self.edges)
        graph = fold_graph_from_record(record, self.nodes)
        self.assertEqual(graph.record_digest, record.record_digest)
        self.assertRegex(graph.record_digest, r"^[0-9a-f]{64}$")

    def test_a_graph_naming_another_record_is_refused(self) -> None:
        key = (1, 0, 30)
        graph = self.inputs.graphs[key]
        # The synthetic graphs carry no digest, so this names one that is not its record's.
        drifted = replace(
            self.inputs,
            graphs={**self.inputs.graphs, key: replace(graph, record_digest="0" * 64)},
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(BundleError, "names record"):
                write_bundle(
                    drifted,
                    records_for(self.inputs),
                    Path(directory) / "bundle",
                    code_commit=COMMIT,
                    project_root=PROJECT_ROOT,
                )

    def test_a_different_node_set_is_refused(self) -> None:
        record = self.record(self.edges, nodes=tuple(reversed(self.nodes)))
        with self.assertRaisesRegex(BundleError, "node set is not the bundle's node order"):
            fold_graph_from_record(record, self.nodes)

    def test_an_edge_outside_the_node_order_is_refused(self) -> None:
        record = self.record(self.edges + (("CPIAUCNS", "NOT_A_NODE"),))
        with self.assertRaisesRegex(BundleError, "outside the bundle's node order"):
            fold_graph_from_record(record, self.nodes)


class ProviderHandoffTests(unittest.TestCase):
    """A loaded bundle must feed the provider the CLI builds, not merely round-trip.

    This is the seam ``run-validation`` depends on: the bundle's frames, histories,
    labels and graphs go in, and a ``FoldInputs`` comes out with the bundle's floor.
    """

    def test_a_loaded_bundle_feeds_the_provider(self) -> None:
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        records = records_for(inputs)
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            write_bundle(
                inputs, records, bundle, code_commit=COMMIT, project_root=PROJECT_ROOT
            )
            loaded = load_bundle(bundle)

        built = canonical_provider(loaded.inputs)
        fold = next(iter(loaded.inputs.folds[1]))
        produced = built.fold_inputs(1, fold.fold_id)

        self.assertEqual(produced.fold.fold_id, fold.fold_id)
        self.assertEqual(produced.horizon, 1)
        self.assertEqual(produced.graph.df_floor, 30)
        self.assertEqual(len(produced.labels), len(fold.month_ends))
        self.assertEqual(
            produced.graph.edge_index.tolist(),
            loaded.inputs.graphs[(1, fold.fold_id, 30)].edge_index.tolist(),
        )


class SearchGeometryTests(unittest.TestCase):
    """What the bundle must carry for the real search, pinned against the plan itself.

    ``run_staged_search`` takes its fold geometry from the provider and applies PR-3.14's
    trim itself, so the bundle must hold every validation fold the plan's rounds name. A
    bundle built from the *trimmed* fold ids is refused, which is why this is asserted
    against ``SearchPlan.baseline()`` rather than against a hand-written list.
    """

    def test_the_registered_plan_requires_every_validation_fold_id(self) -> None:
        plan = SearchPlan.baseline()
        required = set().union(*(set(round_fold_ids(round_)) for round_ in plan.rounds))
        self.assertEqual(required, set(range(FIRST_TEST_FOLD_ID)))
        self.assertEqual(len(required), 40)

    def test_a_provider_missing_a_required_fold_id_is_refused(self) -> None:
        """The mutant: a bundle built from the trimmed ids leaves ids the plan asks for.

        ``run_plan`` refuses exactly this, naming the ids (search.py:727-732). A trimmed
        bundle leaves 39 of them at h = 1, which is why the cell must carry all 40.
        """
        inputs = SyntheticProvider(
            periods=120, train_months=36, horizons=(1,), folds_per_horizon=2
        ).canonical_inputs
        runner = ProviderStagedRunner(canonical_provider(inputs))
        known = {window.fold_id for window in runner.fold_windows(1)}
        self.assertEqual(known, {0, 1})
        plan = SearchPlan.baseline()
        required = set().union(*(set(round_fold_ids(round_)) for round_ in plan.rounds))
        missing = sorted(required - known)
        self.assertEqual(len(missing), 38)
        self.assertIn(39, missing)
        # A trimmed bundle at h = 1 would leave exactly one id missing, and run_plan
        # names it the same way.
        self.assertEqual(sorted(required - (known | set(range(2, 39)))), [39])


class BundleRefusalTests(unittest.TestCase):
    """What a bundle refuses beyond a bad digest.

    A validation bundle is the only thing that decides which labels the run may score, so
    a bundle built under another label bound is refused rather than loaded: the bound is
    what stops a validation label reaching past 2009-12. A file the manifest does not name
    is refused too, because nothing verified it.
    """

    def setUp(self) -> None:
        self.inputs = provider().canonical_inputs
        self.records = records_for(self.inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "bundle"
        write_bundle(
            self.inputs,
            self.records,
            self.bundle,
            code_commit=COMMIT,
            project_root=PROJECT_ROOT,
        )

    def test_a_bundle_under_another_label_bound_is_refused(self) -> None:
        import json

        index_path = self.bundle / INDEX
        index = json.loads(index_path.read_bytes())
        index["label_bound"] = "2025-12"
        index_path.write_bytes(
            json.dumps(index, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        )
        # Re-seal the manifest so the digest check passes and the bound check is what fires.
        import hashlib

        manifest = json.loads((self.bundle / MANIFEST).read_bytes())
        pairs = [(name, hashlib.sha256((self.bundle / name).read_bytes()).hexdigest())
                 for name, _digest in manifest["files"]]
        manifest["files"] = [list(pair) for pair in pairs]
        manifest["content_digest"] = hashlib.sha256(
            json.dumps(sorted(pairs), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        (self.bundle / MANIFEST).write_bytes(
            json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        )
        with self.assertRaisesRegex(BundleError, "label bound"):
            load_bundle(self.bundle)

    def test_a_file_the_manifest_does_not_name_is_refused(self) -> None:
        (self.bundle / "extra.npy").write_bytes(b"not part of the bundle")
        with self.assertRaisesRegex(BundleError, "does not name"):
            load_bundle(self.bundle)

    def test_the_scored_origins_are_the_trimmed_subset(self) -> None:
        from abacus_core.tuning.bundle import scored_origins

        loaded = load_bundle(self.bundle)
        scope = scored_origins(loaded, 1)
        self.assertTrue(set(scope.scored) <= set(scope.evaluated))
        self.assertGreater(len(scope.evaluated), 0)
        self.assertGreater(len(scope.scored), 0)
        self.assertTrue(set(scope.folds) <= set(range(40)))


if __name__ == "__main__":
    unittest.main()
