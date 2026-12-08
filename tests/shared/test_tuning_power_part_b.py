"""Part B of the DU-015 power screen: screen switch, registries, freeze, panel ids."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from abacus_core.attribution import ARM_MODEL_IDS
from abacus_core.model.artefacts import panel_model_id
from abacus_core.model.decoder import ZERO_GRAPH_ARM, build_stgnn
from abacus_core.model.edges import (
    RELATION_MACRO_TO_CORPORATE,
    RELATION_MACRO_TO_MACRO,
    EdgeIndex,
    EdgeKey,
)
from abacus_core.model.fold_fit import V2_EPOCH_CHECKPOINTS, V2_MAX_EPOCHS, FoldGraph
from abacus_core.model.loss import TargetScale
from abacus_core.model.run_specs import RunSpec, enumerate_runs
from abacus_core.model.walkforward import run_matrix
from abacus_core.tuning.bundle import code_digest, fold_graph_from_record, write_bundle
from abacus_core.tuning.cli import expected_context
from abacus_core.tuning.freeze import (
    ExpectedContext,
    FreezeVariant,
    FreezeViolation,
    MaseReference,
    check_freeze,
    load_frozen,
    write_freeze,
)
from abacus_core.tuning.freeze_build import (
    SELECTION_SEAL_FIELD,
    build_freeze,
    selection_seal,
    write_selection_receipt,
)
from abacus_core.tuning.graph import GraphRecord
from abacus_core.tuning.oos import frozen_specs
from abacus_core.tuning.power_launch import v21_union_winner
from abacus_core.tuning.power_registry import (
    POWER_SCREEN,
    SCREEN_POLICY,
    build_v11_registry,
    build_v21_registry,
    cross_new_ids,
    floor_cross_ids,
    neural_stage_ids,
    v11_baseline_id,
    v11_registry_digest,
    v21_registry_digest,
)
from abacus_core.tuning.power_screen import PowerGraphRecord
from abacus_core.tuning.protocol import HORIZONS, Cell, SearchPlan, all_cells
from abacus_core.tuning.providers import CanonicalInputs, SyntheticProvider
from abacus_core.tuning.registry import (
    BASELINE_HEAD_ID,
    BASELINE_NEURAL_ID,
    FORECAST_ALL_PROFILES,
    HEAD_PROFILES,
    INITIAL_DF_FLOOR,
    NEURAL_PROFILES,
    registry_digest,
)
from abacus_core.tuning.selection import Evaluation
from abacus_core.tuning.v2_registry import (
    NETWORK_POLICY,
    build_v2_registry,
    decode_pass1_id,
    pass1_id,
    pass2_id,
    v2_registry_digest,
    v2_search_plan,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMIT = "0123456789abcdef0123456789abcdef01234567"
FREEZE_ID = "registered-validation-2026-12-v1.1"
STARTED = "2026-01-01T00:00:00Z"
MASE = MaseReference(
    reference_id="matched_random_walk_in_sample",
    scale_rule="mean_absolute_error_matched_horizon_random_walk_training_window",
    sample_start="2000-01",
    sample_end="2009-12",
    digest="5" * 64,
)
V1_FREEZE = PROJECT_ROOT / "verification" / "6a-freeze" / "freeze.json"
V1_FREEZE_DIGEST = "edfda81aac6793ba1289bdf401672a81b6ecde40fd1dea8b4705cd3193f6b0f3"
HEAD = next(row for row in HEAD_PROFILES if row.candidate_id == BASELINE_HEAD_ID)
OTHER_NEURAL = next(row.candidate_id for row in NEURAL_PROFILES if row.candidate_id != BASELINE_NEURAL_ID)


def _settings() -> dict[tuple[int, str], tuple[object, int]]:
    return {(cell.horizon, cell.supervision): (HEAD, INITIAL_DF_FLOOR) for cell in all_cells()}


def _pairs_of(graph: FoldGraph, nodes: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((nodes[source], nodes[target]) for source, target in graph.edge_index.t().tolist())


def records_for(inputs: CanonicalInputs) -> tuple[PowerGraphRecord, ...]:
    nodes = tuple(inputs.node_ids)
    return tuple(
        PowerGraphRecord(
            floor=floor, fold_id=fold_id, horizon=horizon, reference="synthetic", row_count=12,
            node_set=nodes, tested=edges, family_size=len(edges),
            relation_0=edges, relation_1=(), fallback=False, estimator="ols", lag_order=1,
            n_obs=(240,) * len(edges),
            edge_index=EdgeIndex(
                key=EdgeKey(arm="arm1", horizon=horizon, fold_id=fold_id, n_nodes=len(nodes)),
                node_ids=nodes, edge_index=inputs.graphs[(horizon, fold_id, floor)].edge_index,
                edge_type=inputs.graphs[(horizon, fold_id, floor)].edge_type,
                edge_weight=torch.ones(len(edges)),
            ),
            candidate_digest="a" * 64, raw_digest="b" * 64, final_digest="c" * 64,
        )
        for horizon, fold_id, floor in sorted(inputs.graphs)
        for edges in (_pairs_of(inputs.graphs[(horizon, fold_id, floor)], nodes),)
    )


class ScreenSwitchTests(unittest.TestCase):
    def test_original_hyperparameters_omit_screen(self) -> None:
        spec = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0)
        self.assertEqual(spec.screen, "original")
        self.assertNotIn("screen", spec.hyperparameters)
        self.assertNotIn("network", spec.hyperparameters)

    def test_power_adds_screen_only(self) -> None:
        original = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0)
        power = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0, screen="power")
        self.assertEqual(power.hyperparameters, {**original.hyperparameters, "screen": "power"})

    def test_enumerate_runs_passes_screen(self) -> None:
        runs = enumerate_runs(horizons=(1,), fold_ids=(0,), screen="power")
        self.assertTrue(all(spec.screen == "power" for spec in runs))

    def test_run_matrix_refuses_mixed_screens(self) -> None:
        original = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0)
        power = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0, screen="power")
        with self.assertRaisesRegex(ValueError, "mix of screens"):
            run_matrix((original, power), lambda key: None)  # type: ignore[arg-type, return-value]


class PanelIdTests(unittest.TestCase):
    def test_original_keeps_v1_and_v2_ids(self) -> None:
        for arm, model_id in ARM_MODEL_IDS.items():
            self.assertEqual(panel_model_id("v1", arm), model_id)
            self.assertEqual(panel_model_id("v1", arm, screen="original"), model_id)
        self.assertEqual(panel_model_id("v2", "arm1"), "stgnn-v2")

    def test_power_panel_ids(self) -> None:
        expected = {
            ("v1", "arm1"): "stgnn-v1_1",
            ("v1", "arm4"): "stgnn-v1_1-arm4",
            ("v1", "arm5"): "stgnn-v1_1-arm5",
            ("v2", "arm1"): "stgnn-v2_1",
            ("v2", "arm4"): "stgnn-v2_1-arm4",
            ("v2", "arm5"): "stgnn-v2_1-arm5",
        }
        for (network, arm), name in expected.items():
            with self.subTest(network=network, arm=arm):
                self.assertEqual(panel_model_id(network, arm, screen="power"), name)
                self.assertRegex(name, r"^[a-z0-9][a-z0-9_-]{0,99}$")
                self.assertNotIn(".", name)


class V11RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.heads = {(cell.horizon, cell.supervision): HEAD for cell in all_cells()}
        self.registry = build_v11_registry(self.heads)

    def test_eight_cells_no_head_profiles_no_i_ids(self) -> None:
        self.assertEqual(len(self.registry.cells), 8)
        self.assertEqual(
            {(item.horizon, item.supervision) for item in self.registry.cells},
            {(cell.horizon, cell.supervision) for cell in all_cells()},
        )
        for item in self.registry.cells:
            self.assertEqual(item.head.candidate_id, BASELINE_HEAD_ID)
            self.assertTrue(all(cid.startswith("C-") for cid in item.neural_stage_ids))
            self.assertFalse(any(cid.startswith("I-") or cid.startswith("H-") for cid in item.neural_stage_ids))

    def test_neural_stage_uses_frozen_head_and_floor_30(self) -> None:
        cpi = neural_stage_ids(HEAD, "cpi_only")
        forecast = neural_stage_ids(HEAD, "forecast_all")
        self.assertEqual(len(cpi), len(NEURAL_PROFILES))
        self.assertEqual(len(forecast), len(NEURAL_PROFILES) + len(FORECAST_ALL_PROFILES))
        self.assertTrue(all(cid.startswith(f"C-{BASELINE_HEAD_ID}-") and cid.endswith("-G30") for cid in cpi))
        self.assertIn(v11_baseline_id(HEAD), cpi)

    def test_cross_lists_floor_30_once(self) -> None:
        retained = (v11_baseline_id(HEAD), f"C-{BASELINE_HEAD_ID}-{OTHER_NEURAL}-G30")
        new = cross_new_ids(HEAD, retained)
        self.assertEqual(len(new), 4)
        self.assertTrue(all("-G15" in cid or "-G20" in cid for cid in new))
        self.assertFalse(any(cid.endswith("-G30") for cid in new))

    def test_v1_registry_digest_unchanged(self) -> None:
        self.assertEqual(
            registry_digest(),
            "7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb",
        )
        self.assertNotEqual(v11_registry_digest(self.registry), registry_digest())


class V21RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v2 = build_v2_registry(_settings())
        self.v21 = build_v21_registry(_settings())

    def test_floor_30_grid_matches_light_network_counts(self) -> None:
        for horizon in HORIZONS:
            self.assertEqual(len(self.v21.pass1_by_horizon[horizon]), len(self.v2.pass1_by_horizon[horizon]))
        self.assertEqual(len(self.v21.pass2_by_cell[(1, "cpi_only")]), 36)
        self.assertEqual(len(self.v21.pass2_by_cell[(1, "forecast_all")]), 108)
        for _key, (_head, floor) in self.v21.cell_settings.items():
            self.assertEqual(floor, INITIAL_DF_FLOOR)

    def test_floor_cross_is_two_new_rows(self) -> None:
        winner = pass2_id(rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=30)
        g15, g20 = floor_cross_ids(winner)
        self.assertTrue(g15.endswith("-G15"))
        self.assertTrue(g20.endswith("-G20"))
        self.assertNotEqual(g15, winner)
        self.assertNotEqual(g20, winner)

    def test_pass1_cannot_win_the_union(self) -> None:
        pass1 = Evaluation(candidate_id=pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20),
                           loss=0.01, complete=True)
        g30 = Evaluation(
            candidate_id=pass2_id(rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=30),
            loss=0.4, complete=True,
        )
        g15 = Evaluation(
            candidate_id=pass2_id(rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=15),
            loss=0.5, complete=True,
        )
        winner = v21_union_winner((g30,), (g15,))
        self.assertEqual(winner, g30.candidate_id)
        self.assertNotEqual(winner, pass1.candidate_id)

    def test_digest_differs_from_v2(self) -> None:
        self.assertNotEqual(v21_registry_digest(self.v21), v2_registry_digest(self.v2))


class VariantKeyTests(unittest.TestCase):
    def test_missing_screen_is_original(self) -> None:
        parsed = FreezeVariant.from_dict(
            {"network": "v2", "network_policy": dict(NETWORK_POLICY)}, "variant",
        )
        self.assertEqual(parsed.screen, "original")
        self.assertIsNone(parsed.screen_policy)
        self.assertEqual(set(parsed.to_dict()), {"network", "network_policy"})

    def test_power_without_screen_policy_is_refused(self) -> None:
        with self.assertRaises(FreezeViolation):
            FreezeVariant.from_dict(
                {"network": "v1", "screen": "power"}, "variant",
            )
        with self.assertRaises(FreezeViolation):
            FreezeVariant.from_dict(
                {"network": "v2", "network_policy": dict(NETWORK_POLICY), "screen": "power"},
                "variant",
            )

    def test_v11_variant_round_trip(self) -> None:
        parsed = FreezeVariant.from_dict(
            {"network": "v1", "screen": "power", "screen_policy": dict(SCREEN_POLICY)},
            "variant",
        )
        self.assertEqual(parsed.network, "v1")
        self.assertEqual(parsed.screen, POWER_SCREEN)
        self.assertEqual(dict(parsed.screen_policy or {}), dict(SCREEN_POLICY))


class FoldGraphRelationTests(unittest.TestCase):
    def test_power_record_carries_relation_1(self) -> None:
        nodes = ("a", "b", "c")
        dummy = EdgeIndex(
            key=EdgeKey(arm="arm1", horizon=1, fold_id=0, n_nodes=3),
            node_ids=nodes,
            edge_index=torch.zeros(2, 0, dtype=torch.int64),
            edge_type=torch.zeros(0, dtype=torch.int64),
            edge_weight=torch.zeros(0, dtype=torch.float32),
        )
        record = PowerGraphRecord(
            floor=30, fold_id=0, horizon=1, reference="synthetic", row_count=12,
            node_set=nodes, tested=(("a", "b"), ("a", "c")), family_size=2,
            relation_0=(("a", "b"),), relation_1=(("a", "c"),), fallback=False,
            estimator="ols", lag_order=3, n_obs=(12, 12), edge_index=dummy,
            candidate_digest="a" * 64, raw_digest="b" * 64, final_digest="c" * 64,
        )
        graph = fold_graph_from_record(record, nodes)
        self.assertEqual(graph.edge_type.tolist(), [RELATION_MACRO_TO_MACRO, RELATION_MACRO_TO_CORPORATE])
        original = GraphRecord(
            floor=30, fold_id=0, horizon=1, reference="synthetic", row_count=12,
            node_set=nodes, candidates=(("a", "b"),), tested=(("a", "b"),), excluded=(),
            family_size=1, p_raw={("a", "b"): 0.01}, q_bh={("a", "b"): 0.05},
            raw_survivors=(("a", "b"),), n_by=1, n_bh_F=1, fallback=False,
            fallback_edges=(), final_edges=(("a", "b"),), estimator="ols", lag_order=1,
            cpi_in_degree=0, isolated_nodes=("c",),
        )
        zeros = fold_graph_from_record(original, nodes)
        self.assertEqual(zeros.edge_type.tolist(), [0])


class PowerLauncherBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = SyntheticProvider(periods=120, train_months=36, horizons=(1,)).canonical_inputs
        self.records = records_for(self.inputs)
        self.graph = self.records[0]

    def test_bundle_screen_roundtrip_and_record_type_rejection(self) -> None:
        from abacus_core.experiment_contracts import ContractViolation
        from abacus_core.tuning.bundle import BundleError, load_bundle
        from abacus_core.tuning.power_launch import _prepare_power_bundle

        path = self.root / "power"
        write_bundle(self.inputs, self.records, path, code_commit=COMMIT,
                     project_root=PROJECT_ROOT, screen="power")
        bundle = load_bundle(path)
        self.assertEqual(bundle.screen, "power")
        arguments = {
            "bundle_out": None, "bundle_inputs": None, "bundle_records": None,
            "code_commit": None, "project_root": None,
        }
        self.assertIs(_prepare_power_bundle(bundle, **arguments), bundle)
        with self.assertRaisesRegex(ContractViolation, "power-screen bundle"):
            _prepare_power_bundle(replace(bundle, screen="original"), **arguments)
        with self.assertRaisesRegex(BundleError, "record type"):
            write_bundle(self.inputs, self.records, self.root / "original",
                         code_commit=COMMIT, project_root=PROJECT_ROOT)
        original = GraphRecord(
            floor=self.graph.floor, fold_id=self.graph.fold_id, horizon=1,
            reference="synthetic", row_count=12, node_set=self.graph.node_set,
            candidates=(), tested=(), excluded=(), family_size=0, p_raw={}, q_bh={},
            raw_survivors=(), n_by=0, n_bh_F=0, fallback=False,
            fallback_edges=(), final_edges=(), estimator="ols", lag_order=1,
            cpi_in_degree=0, isolated_nodes=self.graph.node_set,
        )
        with self.assertRaisesRegex(BundleError, "record type"):
            write_bundle(self.inputs, (original,), self.root / "mislabeled",
                         code_commit=COMMIT, project_root=PROJECT_ROOT, screen="power")
        self.assertFalse((self.root / "mislabeled").exists())

    def test_registered_validation_uses_bundle_graphs_with_same_fold_dates(self) -> None:
        from abacus_core.tuning.bundle import load_bundle
        from abacus_core.tuning.power_launch import _provider_for_power_validation
        from abacus_core.tuning.providers import canonical_provider

        path = self.root / "power-provider"
        write_bundle(self.inputs, self.records, path, code_commit=COMMIT,
                     project_root=PROJECT_ROOT, screen="power")
        bundle = load_bundle(path)
        key = next(iter(bundle.inputs.graphs))
        graph = bundle.inputs.graphs[key]
        changed_edges = torch.zeros((2, 0), dtype=torch.int64) if graph.edge_index.numel() else (
            torch.tensor([[0], [1]], dtype=torch.int64)
        )
        different = replace(graph, edge_index=changed_edges,
                            edge_type=torch.zeros(changed_edges.shape[1], dtype=torch.int64),
                            record_digest="")
        supplied_inputs = replace(bundle.inputs, graphs={**bundle.inputs.graphs, key: different})
        supplied = canonical_provider(supplied_inputs)
        self.assertEqual(supplied.fold(key[0], key[1]).test_positions,
                         canonical_provider(bundle.inputs).fold(key[0], key[1]).test_positions)
        self.assertNotEqual(supplied.graph(*key).edge_index.tolist(), graph.edge_index.tolist())
        selected = _provider_for_power_validation(supplied, bundle, allow_unregistered_device=False)
        self.assertEqual(selected.graph(*key).edge_index.tolist(), graph.edge_index.tolist())
        self.assertIs(_provider_for_power_validation(supplied, bundle, allow_unregistered_device=True), supplied)

    def test_retry_preserves_selection_receipt_and_freeze(self) -> None:
        from abacus_core.experiment_contracts import ContractViolation
        from abacus_core.tuning.power_launch import _commit_recorded_selection

        destinations = tuple(self.root / name for name in ("selection.json", "selection.json.sha256", "freeze.json"))
        for existing in destinations:
            with self.subTest(existing=existing.name):
                existing.write_bytes(b"original evidence")
                with self.assertRaisesRegex(ContractViolation, "already exists"), mock.patch(
                    "abacus_core.tuning.power_launch.build_freeze",
                ) as build:
                    _commit_recorded_selection(
                        {}, selection_path=destinations[0], freeze_path=destinations[2],
                        freeze_id=FREEZE_ID, bundle=None, expected=None, mase_reference=MASE,
                        benchmarks=(), allow_unregistered_device=True,
                    )
                build.assert_not_called()
                self.assertEqual(existing.read_bytes(), b"original evidence")
                self.assertTrue(all(not path.exists() for path in destinations if path != existing))
                existing.unlink()

    def _launch(self, *, mutate=None, graph_mutate=None, distinct=False):
        from abacus_core.tuning.power_launch import run_v11_test

        graph = self.graph
        specs = tuple(
            RunSpec(case=case, arm="arm1", horizon=1, fold_id=graph.fold_id, seed=101,
                    lam=0.0 if case == "cpi_only" else 0.5,
                    df_floor=floor, short_lag_count=lag, screen="power")
            for case, floor, lag in (
                ("cpi_only", 15, 3), ("forecast_all", 20 if distinct else 15, 6 if distinct else 3),
            )
        )
        frozen = SimpleNamespace(cells=tuple(
            SimpleNamespace(cell=SimpleNamespace(horizon=1, supervision=spec.case),
                            selected=SimpleNamespace(df_floor=spec.df_floor)) for spec in specs
        ))
        seen = []

        def build(horizon, fold_id, floor):
            result = replace(graph, horizon=horizon, fold_id=fold_id, floor=floor,
                             n_obs=(240,) * len(graph.tested))
            return result if graph_mutate is None else graph_mutate(result)

        def inputs(spec):
            edges = fold_graph_from_record(build(1, graph.fold_id, spec.df_floor), graph.node_set)
            result = SimpleNamespace(
                horizon=1, fold=SimpleNamespace(fold_id=graph.fold_id), arm="arm1",
                df_floor=spec.df_floor, node_ids=graph.node_set,
                edge_index=edges.edge_index, edge_type=edges.edge_type,
                head_lags=spec.short_lag_count,
            )
            return result if mutate is None else mutate(result)

        def matrix(batch, callback, *_args, **_kwargs):
            self.assertTrue((self.root / "oos" / "power-test-graph-manifest.json").exists())
            for spec in batch:
                fitted = callback((spec.horizon, spec.fold_id, spec.arm))
                self.assertEqual(fitted.df_floor, spec.df_floor)
                self.assertEqual(fitted.head_lags, spec.short_lag_count)
                seen.append(spec.case)
            return tuple(spec.case for spec in batch)

        with mock.patch("abacus_core.tuning.power_launch.load_frozen", return_value=frozen), \
                mock.patch("abacus_core.tuning.cli.expected_context"), \
                mock.patch("abacus_core.tuning.power_launch.require_frozen"), \
                mock.patch("abacus_core.tuning.power_launch.require_test_graph_access"), \
                mock.patch("abacus_core.tuning.oos.frozen_specs", return_value=specs), \
                mock.patch("abacus_core.tuning.oos.run_frozen_matrix", side_effect=matrix) as run:
            results = run_v11_test(
                "synthetic-freeze", "synthetic-expect", {1: (graph.fold_id,)},
                mock.Mock(side_effect=AssertionError("legacy callback must not run")),
                cases=("cpi_only", "forecast_all"), output_root=self.root / "oos",
                screen_n_obs={(1, graph.fold_id): 240}, build_test_graph=build,
                inputs_for_spec=inputs,
            )
        self.assertEqual(results, ("cpi_only", "forecast_all"))
        self.assertEqual(seen, ["cpi_only", "forecast_all"])
        self.assertEqual(run.call_count, 2 if distinct else 1)

    def test_two_cases_with_distinct_floors_and_heads_run_in_separate_batches(self) -> None:
        self._launch(distinct=True)

    def test_matching_graph_is_used_by_both_cases(self) -> None:
        self._launch()

    def test_fitted_graph_divergence_is_rejected(self) -> None:
        from abacus_core.experiment_contracts import ContractViolation

        for field, value in (
            ("edge_index", torch.zeros((2, 0), dtype=torch.int64)),
            ("edge_type", torch.full_like(self.inputs.graphs[(1, self.graph.fold_id, self.graph.floor)].edge_type, 1)),
            ("df_floor", 30), ("horizon", 6), ("arm", "arm2"),
        ):
            with self.subTest(field=field):
                def mutate(inputs, field=field, value=value):
                    setattr(inputs, field, value)
                    return inputs

                with self.assertRaisesRegex(ContractViolation, "do not match"):
                    self._launch(mutate=mutate)
                (self.root / "oos" / "power-test-graph-manifest.json").unlink()

    def test_manifest_graph_with_wrong_fold_is_rejected(self) -> None:
        from abacus_core.experiment_contracts import ContractViolation

        with self.assertRaisesRegex(ContractViolation, "test graph identity"):
            self._launch(graph_mutate=lambda graph: replace(graph, fold_id=graph.fold_id + 1))
        self.assertFalse((self.root / "oos" / "power-test-graph-manifest.json").exists())


class V11FreezeRoundTripTests(unittest.TestCase):
    def setUp(self) -> None:
        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        self.inputs = synthetic.canonical_inputs
        self.records = records_for(self.inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle_path = self.root / "bundle"
        write_bundle(
            self.inputs, self.records, self.bundle_path,
            code_commit=COMMIT, project_root=PROJECT_ROOT, screen="power",
        )
        from abacus_core.tuning.bundle import load_bundle
        self.bundle = load_bundle(self.bundle_path)
        self.cell_settings = _settings()
        self.registry = build_v11_registry({key: head for key, (head, _floor) in self.cell_settings.items()})
        self.expected = ExpectedContext.approved(
            variant={"network": "v1", "screen": "power", "screen_policy": dict(SCREEN_POLICY)},
            cell_settings=self.cell_settings,
            manifests=expected_context(str(self._expect())).manifests,
        )

    def _expect(self) -> Path:
        path = self.root / "expect.json"
        path.write_text(
            json.dumps({
                "manifests": {
                    "code_digest": code_digest(PROJECT_ROOT),
                    "data_digest": "1" * 64,
                    "backend_digest": "2" * 64,
                    "stationarity_digest": "3" * 64,
                    "overlap_pairs_digest": "4" * 64,
                }
            }),
            encoding="utf-8",
        )
        return path

    def _selection(self) -> dict[str, object]:
        cells = []
        for horizon in HORIZONS:
            for case, lam in (("cpi_only", 0.0), ("forecast_all", 0.2)):
                winner = v11_baseline_id(HEAD)
                other = f"C-{BASELINE_HEAD_ID}-{OTHER_NEURAL}-G30"
                g15 = f"C-{BASELINE_HEAD_ID}-{BASELINE_NEURAL_ID}-G15"
                cells.append({
                    "cell_id": Cell(horizon=horizon, supervision=case).cell_id,
                    "horizon": horizon,
                    "supervision": case,
                    "candidate_id": winner,
                    "head_id": BASELINE_HEAD_ID,
                    "neural_id": BASELINE_NEURAL_ID,
                    "lambda_weight": lam,
                    "df_floor": INITIAL_DF_FLOOR,
                    "trace": [
                        {"candidate_id": winner, "loss": 0.4, "complete": True, "eligible": True},
                        {"candidate_id": other, "loss": 0.8, "complete": True, "eligible": True},
                        {"candidate_id": g15, "loss": 0.7, "complete": True, "eligible": True},
                    ],
                })
        document: dict[str, object] = {
            "plan_digest": SearchPlan.baseline().digest,
            "registry_digest": v11_registry_digest(self.registry),
            "device": "cpu",
            "development_run": True,
            "started_at_utc": STARTED,
            "bundle": {"content_digest": self.bundle.manifest.content_digest},
            "selections": cells,
        }
        document[SELECTION_SEAL_FIELD] = selection_seal(document)
        return document

    def test_round_trip(self) -> None:
        selection = self._selection()
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        record = build_freeze(
            self.bundle, selection, self.expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        self.assertEqual(record.variant.screen, "power")  # type: ignore[union-attr]
        self.assertEqual(record.variant.network, "v1")  # type: ignore[union-attr]
        out = self.root / "freeze.json"
        write_freeze(record, out)
        loaded = load_frozen(out)
        self.assertEqual(loaded.freeze_digest, record.freeze_digest)
        check = check_freeze(loaded, self.expected)
        self.assertTrue(check.ok, check.reasons)
        specs = frozen_specs(loaded, {1: (40,)}, cases=("cpi_only", "forecast_all"), arms=("arm1", "arm4", "arm5"))
        self.assertEqual({spec.screen for spec in specs}, {"power"})
        self.assertEqual({spec.network for spec in specs}, {"v1"})
        self.assertEqual({spec.arm for spec in specs}, {"arm1", "arm4", "arm5"})
        arm1 = next(spec for spec in specs if spec.arm == "arm1" and spec.horizon == 1 and spec.case == "cpi_only")
        arm5 = next(spec for spec in specs if spec.arm == "arm5" and spec.horizon == 1 and spec.case == "cpi_only")
        self.assertEqual(arm1.hyperparameters, arm5.hyperparameters)
        self.assertEqual(arm1.hyperparameters.get("screen"), "power")
        scale = TargetScale(torch.zeros(2), torch.ones(2))
        model = build_stgnn(
            network="v1", in_features=6, horizon=1, hidden=16, dropout=0.1,
            target_nodes=(0, 1), scale=scale, arm=ZERO_GRAPH_ARM,
        )
        self.assertTrue(model.zero_graph)


class V21FreezeRoundTripTests(unittest.TestCase):
    def setUp(self) -> None:
        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        self.inputs = synthetic.canonical_inputs
        self.records = records_for(self.inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle_path = self.root / "bundle"
        write_bundle(
            self.inputs, self.records, self.bundle_path,
            code_commit=COMMIT, project_root=PROJECT_ROOT, screen="power",
        )
        from abacus_core.tuning.bundle import load_bundle
        self.bundle = load_bundle(self.bundle_path)
        self.cell_settings = _settings()
        self.registry = build_v21_registry(self.cell_settings)
        self.expected = ExpectedContext.approved(
            variant={
                "network": "v2",
                "network_policy": NETWORK_POLICY,
                "screen": "power",
                "screen_policy": dict(SCREEN_POLICY),
            },
            cell_settings=self.cell_settings,
            manifests=expected_context(str(self._expect())).manifests,
        )

    def _expect(self) -> Path:
        path = self.root / "expect.json"
        path.write_text(
            json.dumps({
                "manifests": {
                    "code_digest": code_digest(PROJECT_ROOT),
                    "data_digest": "1" * 64,
                    "backend_digest": "2" * 64,
                    "stationarity_digest": "3" * 64,
                    "overlap_pairs_digest": "4" * 64,
                }
            }),
            encoding="utf-8",
        )
        return path

    def _lock_trace(self, winner: str) -> dict[str, object]:
        layers, _, _, _ = decode_pass1_id(winner)
        rows = next(iter(self.registry.pass1_by_horizon.values()))
        return {
            "evaluations": [
                {"candidate_id": row.candidate_id,
                 "loss": 0.2 if row.candidate_id == winner else 0.9,
                 "complete": True}
                for row in rows if row.rgat_layers == layers
            ],
            "winner": winner,
        }

    def _selection(self) -> dict[str, object]:
        lock_winner_1 = pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20)
        lock_winner_2 = pass1_id(rgat_layers=2, learning_rate=0.003, weight_decay=0.1, epochs=40)
        lock = {
            "1": self._lock_trace(lock_winner_1),
            "2": self._lock_trace(lock_winner_2),
        }
        cells = []
        for horizon in HORIZONS:
            for case, lam in (("cpi_only", 0.0), ("forecast_all", 0.2)):
                g30 = pass2_id(
                    rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=lam, df_floor=INITIAL_DF_FLOOR,
                )
                g15, g20 = floor_cross_ids(g30)
                pass2_rows = self.registry.pass2_by_cell[(horizon, case)]
                cells.append({
                    "cell_id": Cell(horizon=horizon, supervision=case).cell_id,
                    "horizon": horizon,
                    "supervision": case,
                    "candidate_id": g15,
                    "head_id": BASELINE_HEAD_ID,
                    "neural_id": g15,
                    "lambda_weight": lam,
                    "df_floor": 15,
                    "lock": lock,
                    "trace": [
                        {"candidate_id": row.candidate_id,
                         "loss": 0.5 if row.candidate_id == g30 else 0.8,
                         "complete": True, "eligible": True}
                        for row in pass2_rows
                    ] + [
                        {"candidate_id": g15, "loss": 0.3, "complete": True, "eligible": True},
                        {"candidate_id": g20, "loss": 0.6, "complete": True, "eligible": True},
                    ],
                })
        document: dict[str, object] = {
            "plan_digest": v2_search_plan().digest,
            "registry_digest": v21_registry_digest(self.registry),
            "device": "cpu",
            "development_run": True,
            "started_at_utc": STARTED,
            "bundle": {"content_digest": self.bundle.manifest.content_digest},
            "pass1": {str(h): {"rows": [dict(row, eligible=True) for depth in ("1", "2")
                                            for row in lock[depth]["evaluations"]],
                                "lock": lock} for h in HORIZONS},
            "selections": cells,
        }
        document[SELECTION_SEAL_FIELD] = selection_seal(document)
        return document

    def test_round_trip_floor_cross_winner(self) -> None:
        selection = self._selection()
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        record = build_freeze(
            self.bundle, selection, self.expected,
            freeze_id="registered-validation-2026-12-v2.1", mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        self.assertEqual(record.variant.screen, "power")  # type: ignore[union-attr]
        self.assertEqual(record.variant.network, "v2")  # type: ignore[union-attr]
        out = self.root / "freeze.json"
        write_freeze(record, out)
        loaded = load_frozen(out)
        check = check_freeze(loaded, self.expected)
        self.assertTrue(check.ok, check.reasons)
        specs = frozen_specs(loaded, {1: (40,)}, cases=("cpi_only",), arms=("arm1",))
        self.assertEqual({spec.screen for spec in specs}, {"power"})
        self.assertEqual({spec.network for spec in specs}, {"v2"})
        self.assertEqual({spec.df_floor for spec in specs}, {15})

    def test_floor_cross_of_a_non_winner_is_refused(self) -> None:
        from abacus_core.tuning.freeze_build import FreezeBuildError

        selection = self._selection()
        cells = selection["selections"]
        assert isinstance(cells, list)
        for entry in cells:
            assert isinstance(entry, dict)
            lam = float(entry["lambda_weight"])  # type: ignore[arg-type]
            other = pass2_id(
                rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=lam, df_floor=INITIAL_DF_FLOOR,
            )
            other_g15, _other_g20 = floor_cross_ids(other)
            trace = entry["trace"]
            assert isinstance(trace, list)
            trace.append({"candidate_id": other_g15, "loss": 0.1, "complete": True, "eligible": True})
            entry["candidate_id"] = other_g15
            entry["neural_id"] = other_g15
            entry["df_floor"] = 15
        selection.pop(SELECTION_SEAL_FIELD, None)
        selection[SELECTION_SEAL_FIELD] = selection_seal(selection)
        path = self.root / "selection-nonwinner.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        with self.assertRaises(FreezeBuildError) as refused:
            build_freeze(
                self.bundle, selection, self.expected,
                freeze_id="registered-validation-2026-12-v2.1", mase_reference=MASE,
                allow_unregistered_device=True, selection_path=path,
            )
        self.assertIn("Pass 2 rows differ from the approved table", str(refused.exception))
    def test_v21_budget_hours_cover_pass2_and_the_floor_cross(self) -> None:
        import inspect

        from abacus_core.model.run_specs import budget_hours
        from abacus_core.tuning.power_launch import (
            report_v21_budget,
            run_v11_validation,
            run_v21_validation,
        )
        from abacus_core.tuning.v2_launch import V2_DEFAULT_WORKERS

        budget = report_v21_budget(seconds_per_fit=1.0, n_pass2=10, n_floor_cross=4, workers=4)
        self.assertEqual(budget["pass1_fits"], 96 * 40 * 3)
        self.assertEqual(budget["pass2_fits"], 10)
        self.assertEqual(budget["floor_cross_fits"], 4)
        self.assertEqual(budget["fits"], 96 * 40 * 3 + 14)
        self.assertAlmostEqual(budget["hours"], budget_hours(96 * 40 * 3 + 14, 1.0))
        self.assertEqual(
            inspect.signature(run_v11_validation).parameters["device"].default, "cuda",
        )
        self.assertEqual(
            inspect.signature(run_v21_validation).parameters["device"].default, "cuda",
        )
        self.assertEqual(
            inspect.signature(run_v11_validation).parameters["workers"].default, V2_DEFAULT_WORKERS,
        )

    def test_v21_pass2_count_skips_the_eight_held_cpi_settings(self) -> None:
        from abacus_core.tuning.power_launch import _pass2_new_fits
        from abacus_core.tuning.protocol import HORIZONS, VALIDATION_SEEDS
        from abacus_core.tuning.v2_launch import _is_held_pass2
        registry = build_v21_registry(_settings())
        held = sum(
            1
            for (_horizon, case), rows in registry.pass2_by_cell.items()
            for row in rows
            if case == "cpi_only" and _is_held_pass2(row)
        )
        self.assertEqual(held, 8)
        total = sum(len(rows) for rows in registry.pass2_by_cell.values())
        per_setting = len(VALIDATION_SEEDS) * 40
        counted = _pass2_new_fits(registry, {horizon: 40 for horizon in HORIZONS})
        self.assertEqual(counted, (total - held) * per_setting)
        self.assertLess(counted, total * per_setting)

    def test_v11_validation_writes_bundle_selection_receipt_and_freeze(self) -> None:
        import numpy as np
        from abacus_core.tuning.power_launch import run_v11_validation
        from abacus_core.tuning.runner import ProviderStagedRunner
        from abacus_core.tuning.search import ResultRecord

        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        records = records_for(synthetic.canonical_inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        expect = root / "expect.json"
        expect.write_text(json.dumps({
            "manifests": {
                "code_digest": code_digest(PROJECT_ROOT),
                "data_digest": "1" * 64,
                "backend_digest": "2" * 64,
                "stationarity_digest": "3" * 64,
                "overlap_pairs_digest": "4" * 64,
            }
        }), encoding="utf-8")
        registry = build_v11_registry({key: head for key, (head, _floor) in _settings().items()})
        expected = ExpectedContext.approved(
            variant={"network": "v1", "screen": "power", "screen_policy": dict(SCREEN_POLICY)},
            cell_settings=_settings(),
            manifests=expected_context(str(expect)).manifests,
        )

        def fake_run(
            self: ProviderStagedRunner, cell: Cell, config_id: str, seed: int, folds: tuple[int, ...],
        ) -> ResultRecord:
            level = 0.0 if config_id == v11_baseline_id(HEAD) else 1.0
            count = sum(len(fold.test_positions) for fold in self.fold_windows(cell.horizon)
                        if fold.fold_id in folds)
            values = np.full(count, level, dtype=np.float64)
            return ResultRecord(
                cell=cell, config_id=config_id, seed=seed, folds=folds,
                predictions=values, labels=np.zeros(count, dtype=np.float64), mask=np.ones(count, dtype=bool),
            )

        with mock.patch.object(ProviderStagedRunner, "run", fake_run):
            run_v11_validation(
                synthetic, registry, seconds_per_fit=1.0, workers=1, device="cpu",
                selection_path=root / "selection.json", freeze_path=root / "freeze.json",
                freeze_id=FREEZE_ID, expected=expected, mase_reference=MASE,
                allow_unregistered_device=True, started_at_utc=STARTED,
                bundle_out=root / "bundle", bundle_inputs=synthetic.canonical_inputs,
                bundle_records=records, code_commit=COMMIT, project_root=PROJECT_ROOT,
            )
        self.assertTrue((root / "bundle").is_dir())
        self.assertTrue((root / "selection.json.sha256").is_file())
        loaded = load_frozen(root / "freeze.json")
        self.assertEqual(loaded.variant.screen, "power")  # type: ignore[union-attr]
        self.assertTrue(check_freeze(loaded, expected).ok)
        selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
        self.assertNotIn("pass1", selection)
        self.assertEqual(selection["device"], "cpu")

        spawned: list[int] = []

        def fake_map(fn, jobs, workers):  # type: ignore[no-untyped-def]
            spawned.append(int(workers))
            return [fn(job) for job in jobs]

        with mock.patch.object(ProviderStagedRunner, "run", fake_run), \
                mock.patch("abacus_core.model.walkforward._map_spawned", fake_map):
            run_v11_validation(
                synthetic, registry, seconds_per_fit=1.0, workers=2, device="cpu",
                selection_path=root / "selection-spawn.json", freeze_path=root / "freeze-spawn.json",
                freeze_id=FREEZE_ID, expected=expected, mase_reference=MASE,
                allow_unregistered_device=True, started_at_utc=STARTED,
                bundle_out=root / "bundle-spawn", bundle_inputs=synthetic.canonical_inputs,
                bundle_records=records, code_commit=COMMIT, project_root=PROJECT_ROOT,
            )
        self.assertGreater(len(spawned), 0)
        self.assertTrue(all(count == 2 for count in spawned))

    def test_v11_test_gates_before_building_graphs_and_writes_the_manifest_first(self) -> None:
        import numpy as np
        from abacus_core.experiment_contracts import ContractViolation
        from abacus_core.tuning.freeze import OriginGeometry
        from abacus_core.tuning.power_launch import run_v11_test, run_v11_validation
        from abacus_core.tuning.runner import ProviderStagedRunner
        from abacus_core.tuning.search import ResultRecord
        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        records = records_for(synthetic.canonical_inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        manifests = {
            "code_digest": code_digest(PROJECT_ROOT),
            "data_digest": "1" * 64,
            "backend_digest": "2" * 64,
            "stationarity_digest": "3" * 64,
            "overlap_pairs_digest": "4" * 64,
        }
        expect = root / "expect.json"
        expect.write_text(json.dumps({"manifests": manifests}), encoding="utf-8")
        settings = _settings()
        registry = build_v11_registry({key: head for key, (head, _floor) in settings.items()})
        expected = ExpectedContext.approved(
            variant={"network": "v1", "screen": "power", "screen_policy": dict(SCREEN_POLICY)},
            cell_settings=settings,
            manifests=expected_context(str(expect)).manifests,
        )

        def fake_run(
            self: ProviderStagedRunner, cell: Cell, config_id: str, seed: int, folds: tuple[int, ...],
        ) -> ResultRecord:
            level = 0.0 if config_id.endswith(f"-{BASELINE_NEURAL_ID}-G{INITIAL_DF_FLOOR}") else 1.0
            count = sum(len(fold.test_positions) for fold in self.fold_windows(cell.horizon)
                        if fold.fold_id in folds)
            values = np.full(count, level, dtype=np.float64)
            return ResultRecord(
                cell=cell, config_id=config_id, seed=seed, folds=folds,
                predictions=values, labels=np.zeros(count, dtype=np.float64), mask=np.ones(count, dtype=bool),
            )

        with mock.patch.object(ProviderStagedRunner, "run", fake_run):
            run_v11_validation(
                synthetic, registry, seconds_per_fit=1.0, workers=1, device="cuda",
                selection_path=root / "selection.json", freeze_path=root / "freeze.json",
                freeze_id=FREEZE_ID, expected=expected, mase_reference=MASE,
                started_at_utc=STARTED,
                bundle_out=root / "bundle", bundle_inputs=synthetic.canonical_inputs,
                bundle_records=records, code_commit=COMMIT, project_root=PROJECT_ROOT,
            )
        frozen = load_frozen(root / "freeze.json")
        self.assertFalse(frozen.test_only)
        geometry = {
            item.cell.cell_id: {
                "folds": list(item.folds),
                "origins_per_fold": len(item.origins.evaluated) // len(item.folds),
            }
            for item in frozen.cells
        }
        masks = {item.cell.cell_id: item.origins.mask_digest for item in frozen.cells}
        expect.write_text(json.dumps({
            "manifests": manifests, "geometry": geometry, "masks": masks,
        }), encoding="utf-8")
        checked = replace(expected, geometry={key: OriginGeometry.from_dict(value) for key, value in geometry.items()},
                          masks=masks)
        self.assertIsInstance(next(iter(checked.geometry.values())), OriginGeometry)  # type: ignore[union-attr]
        context_patch = mock.patch("abacus_core.tuning.cli.expected_context", return_value=checked)
        context_patch.start()
        self.addCleanup(context_patch.stop)

        calls: list[tuple[int, int, int]] = []

        def build_test_graph(horizon: int, fold_id: int, floor: int) -> PowerGraphRecord:
            calls.append((horizon, fold_id, floor))
            nodes = ("a", "b", "c")
            dummy = EdgeIndex(
                key=EdgeKey(arm="arm1", horizon=horizon, fold_id=fold_id, n_nodes=3),
                node_ids=nodes,
                edge_index=torch.zeros(2, 0, dtype=torch.int64),
                edge_type=torch.zeros(0, dtype=torch.int64),
                edge_weight=torch.zeros(0, dtype=torch.float32),
            )
            return PowerGraphRecord(
                floor=floor, fold_id=fold_id, horizon=horizon, reference="synthetic", row_count=240,
                node_set=nodes, tested=(("a", "b"), ("a", "c")), family_size=2,
                relation_0=(("a", "b"), ("a", "c")), relation_1=(), fallback=False,
                estimator="ols", lag_order=3, n_obs=(240, 240), edge_index=dummy,
                candidate_digest="a" * 64, raw_digest="b" * 64, final_digest="c" * 64,
            )

        with self.assertRaises(ContractViolation) as refused:
            run_v11_test(
                str(root / "freeze.json"), str(expect), {1: (40,)}, lambda key: key,
                cases=("cpi_only",), output_root=root / "refused",
                screen_n_obs={(1, 40): 40}, build_test_graph=build_test_graph,
            )
        self.assertIn("median MDE", str(refused.exception))
        self.assertEqual(calls, [])
        self.assertFalse((root / "refused" / "power-test-graph-manifest.json").exists())

        seen: list[bool] = []

        def matrix(*_args: object, **_kwargs: object) -> tuple[()]:
            seen.append((root / "oos" / "power-test-graph-manifest.json").is_file())
            return ()

        with mock.patch("abacus_core.tuning.oos.run_frozen_matrix", matrix):
            run_v11_test(
                str(root / "freeze.json"), str(expect), {1: (40,)}, lambda key: key,
                cases=("cpi_only",), output_root=root / "oos",
                screen_n_obs={(1, 40): 240}, build_test_graph=build_test_graph,
            )
        self.assertEqual(seen, [True])
        self.assertEqual(calls, [(1, 40, INITIAL_DF_FLOOR)])
        manifest = json.loads((root / "oos" / "power-test-graph-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest[0]["n_obs"], 240)
        self.assertEqual(manifest[0]["floor"], INITIAL_DF_FLOOR)
        self.assertIn("mde", manifest[0])

        def mismatched(horizon: int, fold_id: int, floor: int) -> PowerGraphRecord:
            return replace(build_test_graph(horizon, fold_id, floor), n_obs=(100,))

        with self.assertRaises(ContractViolation) as mismatched_gate:
            run_v11_test(
                str(root / "freeze.json"), str(expect), {1: (40,)}, lambda key: key,
                cases=("cpi_only",), output_root=root / "mismatch",
                screen_n_obs={(1, 40): 240}, build_test_graph=mismatched,
            )
        self.assertIn("does not match", str(mismatched_gate.exception))
        self.assertFalse((root / "mismatch" / "power-test-graph-manifest.json").exists())

        def mixed(horizon: int, fold_id: int, floor: int) -> PowerGraphRecord:
            return replace(build_test_graph(horizon, fold_id, floor), n_obs=(240, 150))

        with mock.patch("abacus_core.tuning.oos.run_frozen_matrix", lambda *_a, **_k: ()):
            run_v11_test(
                str(root / "freeze.json"), str(expect), {1: (40,)}, lambda key: key,
                cases=("cpi_only",), output_root=root / "mixed_ok",
                screen_n_obs={(1, 40): 150}, build_test_graph=mixed,
            )
        mixed_manifest = json.loads(
            (root / "mixed_ok" / "power-test-graph-manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(mixed_manifest[0]["n_obs"], 150)

        with self.assertRaises(ContractViolation) as mixed_gate:
            run_v11_test(
                str(root / "freeze.json"), str(expect), {1: (40,)}, lambda key: key,
                cases=("cpi_only",), output_root=root / "mixed",
                screen_n_obs={(1, 40): 240}, build_test_graph=mixed,
            )
        self.assertIn("does not match", str(mixed_gate.exception))
        self.assertFalse((root / "mixed" / "power-test-graph-manifest.json").exists())

        def empty_obs(horizon: int, fold_id: int, floor: int) -> PowerGraphRecord:
            return replace(build_test_graph(horizon, fold_id, floor), n_obs=())

        with self.assertRaises(ContractViolation) as empty_gate:
            run_v11_test(
                str(root / "freeze.json"), str(expect), {1: (40,)}, lambda key: key,
                cases=("cpi_only",), output_root=root / "empty_obs",
                screen_n_obs={(1, 40): 240}, build_test_graph=empty_obs,
            )
        self.assertIn("does not match", str(empty_gate.exception))
        self.assertFalse((root / "empty_obs" / "power-test-graph-manifest.json").exists())

    def test_v21_validation_writes_the_three_block_selection_and_freeze(self) -> None:
        import numpy as np
        from abacus_core.tuning.power_launch import run_v21_validation
        from abacus_core.tuning.search import ResultRecord
        from abacus_core.tuning.v2_launch import (
            V2HorizonLock,
            V2Selection,
            evaluations_from_records,
        )
        from abacus_core.tuning.v2_registry import pass1_lock

        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        records = records_for(synthetic.canonical_inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        expect = root / "expect.json"
        expect.write_text(json.dumps({
            "manifests": {
                "code_digest": code_digest(PROJECT_ROOT),
                "data_digest": "1" * 64,
                "backend_digest": "2" * 64,
                "stationarity_digest": "3" * 64,
                "overlap_pairs_digest": "4" * 64,
            }
        }), encoding="utf-8")
        settings = _settings()
        registry = build_v21_registry(settings)
        expected = ExpectedContext.approved(
            variant={
                "network": "v2",
                "network_policy": NETWORK_POLICY,
                "screen": "power",
                "screen_policy": dict(SCREEN_POLICY),
            },
            cell_settings=settings,
            manifests=expected_context(str(expect)).manifests,
        )
        lock_1 = pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20)
        lock_2 = pass1_id(rgat_layers=2, learning_rate=0.003, weight_decay=0.1, epochs=40)
        other_1 = pass1_id(rgat_layers=1, learning_rate=0.03, weight_decay=3.0, epochs=200)

        def one(cell: Cell, config_id: str, level: float) -> tuple[ResultRecord, ...]:
            count = len(synthetic.fold(cell.horizon, 0).test_positions)
            values = np.full(count, level, dtype=np.float64)
            return tuple(
                ResultRecord(
                    cell=cell, config_id=config_id, seed=seed, folds=(0,),
                    predictions=values, labels=np.zeros(count, dtype=np.float64), mask=np.ones(count, dtype=bool),
                )
                for seed in (0, 1, 2)
            )

        pass1: dict[int, tuple[ResultRecord, ...]] = {}
        locks: dict[int, V2HorizonLock] = {}
        pass2: dict[tuple[int, str], tuple[ResultRecord, ...]] = {}
        winners: dict[tuple[int, str], str] = {}
        for horizon in HORIZONS:
            cpi = Cell(horizon=horizon, supervision="cpi_only")
            rows = one(cpi, lock_1, 0.1) + one(cpi, other_1, 0.9) + one(cpi, lock_2, 0.1)
            pass1[horizon] = rows
            locks[horizon] = V2HorizonLock(
                horizon=horizon,
                by_depth=pass1_lock(evaluations_from_records(
                    rows, {0: synthetic.fold(horizon, 0)}, cpi,
                )),
            )
            for case, lam in (("cpi_only", 0.0), ("forecast_all", 0.2)):
                cell = Cell(horizon=horizon, supervision=case)
                g30 = pass2_id(
                    rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=lam, df_floor=INITIAL_DF_FLOOR,
                )
                pass2[(horizon, case)] = one(cell, g30, 0.5)
                winners[(horizon, case)] = g30
        expected = replace(
            expected,
            v2_pass1_ids=dict.fromkeys(HORIZONS, (lock_1, other_1, lock_2)),
            v2_pass2_ids={key: (candidate,) for key, candidate in winners.items()},
        )
        prepared = V2Selection(
            plan_digest=expected.plan_digest, registry_digest=expected.registry_digest,
            device="cpu", pass1=pass1, pass1_evaluations={}, locks=locks,
            pass2=pass2, pass2_evaluations={}, winners=winners, development_run=True,
        )

        def fake_dispatch(
            jobs: list[tuple[object, ...]], *, workers: int, progress: str | None = None,
        ) -> list[ResultRecord]:
            del workers, progress
            out: list[ResultRecord] = []
            for job in jobs:
                config_id = str(job[4])
                cell = job[3]
                seed = int(job[5])  # type: ignore[arg-type]
                fold_id = int(job[6])  # type: ignore[arg-type]
                level = 0.1 if config_id.endswith("-G15") else 0.9
                count = len(synthetic.fold(cell.horizon, fold_id).test_positions)
                values = np.full(count, level, dtype=np.float64)
                out.append(ResultRecord(
                    cell=cell, config_id=config_id, seed=seed, folds=(fold_id,),  # type: ignore[arg-type]
                    predictions=values, labels=np.zeros(count, dtype=np.float64), mask=np.ones(count, dtype=bool),
                ))
            return out

        def search_after_clock(*_args: object, **_kwargs: object) -> V2Selection:
            clock.assert_called_once()
            return prepared

        with mock.patch("abacus_core.tuning.power_launch._utc_now", return_value=STARTED) as clock, \
                mock.patch("abacus_core.tuning.power_launch._run_v2_search", side_effect=search_after_clock) as search, \
                mock.patch("abacus_core.tuning.v2_launch._dispatch", fake_dispatch):
            run_v21_validation(
                synthetic, registry, seconds_per_fit=1.0, workers=1, device="cpu",
                selection_path=root / "selection.json", freeze_path=root / "freeze.json",
                freeze_id="registered-validation-2026-12-v2.1", expected=expected, mase_reference=MASE,
                allow_unregistered_device=True,
                bundle_out=root / "bundle", bundle_inputs=synthetic.canonical_inputs,
                bundle_records=records, code_commit=COMMIT, project_root=PROJECT_ROOT,
            )
        self.assertIs(search.call_args.args[0], synthetic)
        clock.assert_called_once()
        self.assertEqual(search.call_args.kwargs["checkpoints"], V2_EPOCH_CHECKPOINTS)
        self.assertEqual(search.call_args.kwargs["pass1_epochs"], V2_MAX_EPOCHS)
        loaded = load_frozen(root / "freeze.json")
        self.assertEqual(loaded.variant.network, "v2")  # type: ignore[union-attr]
        self.assertEqual(loaded.variant.screen, "power")  # type: ignore[union-attr]
        self.assertTrue(all(item.selected.df_floor == 15 for item in loaded.cells))
        document = json.loads((root / "selection.json").read_text(encoding="utf-8"))
        self.assertIn("pass1", document)
        self.assertTrue((root / "selection.json.sha256").is_file())


class RecordedFreezeStillLoadsTests(unittest.TestCase):
    def test_v1_freeze_digest_and_original_screen(self) -> None:
        record = load_frozen(V1_FREEZE)
        self.assertEqual(record.freeze_digest, V1_FREEZE_DIGEST)
        self.assertIsNone(record.variant)
        specs = frozen_specs(record, {1: (40,)}, cases=("cpi_only",), arms=("arm1",))
        self.assertEqual({spec.screen for spec in specs}, {"original"})
        self.assertTrue(all("screen" not in spec.hyperparameters for spec in specs))


class V21BenchmarkReplayCliTests(unittest.TestCase):
    """T7: run-v2-validation --benchmark-root / ABACUS_BENCH_ROOT carries verified v1 benchmarks without refit."""

    RECORDED_ROOT = PROJECT_ROOT / "verification" / "6a-arm1-oos" / "root"

    def _fixture(self) -> dict[str, object]:
        import numpy as np
        import pandas as pd
        from abacus_core.model.ar_skip import ANNUALISATION
        from abacus_core.model.artefacts import (
            PANEL_COLUMNS,
            read_benchmark_freeze,
            write_benchmark_freeze,
            write_panel,
        )
        from abacus_core.timing import scoreable_validation_origins
        from abacus_core.tuning.bundle import load_bundle
        from abacus_core.tuning.power_registry import build_v21_registry
        from abacus_core.tuning.search import ResultRecord
        from abacus_core.tuning.v2_launch import (
            V2HorizonLock,
            V2Selection,
            evaluations_from_records,
        )
        from abacus_core.tuning.v2_registry import cell_settings_from_v1_cells, pass1_lock

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)

        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        records = records_for(synthetic.canonical_inputs)
        bundle_dir = root / "bundle"
        write_bundle(
            synthetic.canonical_inputs, records, bundle_dir,
            code_commit=COMMIT, project_root=PROJECT_ROOT, screen=POWER_SCREEN,
        )
        bundle = load_bundle(bundle_dir)

        expect = root / "expect.json"
        expect.write_text(json.dumps({
            "manifests": {
                "code_digest": code_digest(PROJECT_ROOT),
                "data_digest": "1" * 64,
                "backend_digest": "2" * 64,
                "stationarity_digest": "3" * 64,
                "overlap_pairs_digest": "4" * 64,
            }
        }), encoding="utf-8")
        mase_path = root / "mase.json"
        mase_path.write_text(json.dumps({
            "reference_id": MASE.reference_id,
            "scale_rule": MASE.scale_rule,
            "sample_start": MASE.sample_start,
            "sample_end": MASE.sample_end,
            "digest": MASE.digest,
        }), encoding="utf-8")

        v1 = load_frozen(V1_FREEZE)
        settings = cell_settings_from_v1_cells(v1.cells)
        registry = build_v21_registry(settings)
        expected = expected_context(
            str(expect),
            variant={
                "network": "v2",
                "network_policy": dict(NETWORK_POLICY),
                "screen": POWER_SCREEN,
                "screen_policy": dict(SCREEN_POLICY),
            },
            v1_freeze_path=str(V1_FREEZE),
        )

        # Build a valid synthetic benchmark root carrying the real v1 benchmark freeze winners
        # and validation targets computed from this synthetic bundle's CPI levels.
        bench_root = root / "bench_root"
        bench_root.mkdir()
        real_configs = read_benchmark_freeze(self.RECORDED_ROOT).configs
        write_benchmark_freeze(bench_root, list(real_configs.values()))
        bench_freeze = read_benchmark_freeze(bench_root)

        val_rows = []
        val_scales = []
        cpi_levels = bundle.inputs.levels[bundle.inputs.cpi_node]
        for h in HORIZONS:
            trim = scoreable_validation_origins(bundle.inputs.folds[h], h, label_bound=bundle.inputs.label_bound)
            fold_by_pos = {
                pos: fold.fold_id
                for fold in bundle.inputs.folds[h]
                for pos in fold.test_positions
            }
            for pos, origin in zip(trim.positions, trim.origins, strict=True):
                target_val = (ANNUALISATION / h) * (float(cpi_levels.iloc[pos + h]) - float(cpi_levels.iloc[pos]))
                fid = fold_by_pos[pos]
                val_rows.append({
                    "model_id": "matched_rw", "case": "cpi_only", "arm": "arm1", "config_id": "matched_rw",
                    "fold_id": fid, "h": h, "origin": pd.Timestamp(origin).normalize(),
                    "target_value": target_val, "forecast": target_val + 0.1, "scored": True,
                })
            val_scales.extend({"fold_id": fid, "h": h, "scale": 1.0} for fid in trim.fold_ids)
        write_panel(
            pd.DataFrame(val_rows, columns=PANEL_COLUMNS),
            pd.DataFrame(val_scales),
            bench_root,
            name="benchmarks-validation",
            period="validation",
            code_commit=COMMIT,
            freeze_digest=None,
        )
        test_rows = [
            {
                "model_id": model_id, "case": "cpi_only", "arm": "arm1", "config_id": model_id,
                "fold_id": 40, "h": h, "origin": pd.Timestamp("2012-01-31"),
                "target_value": 2.0, "forecast": 2.1, "scored": True,
            }
            for h in HORIZONS
            for model_id in ("matched_rw", "bridge_regression", "sarima_univariate", "xgboost_full_pool")
        ]
        test_scales = [{"fold_id": 40, "h": h, "scale": 1.0} for h in HORIZONS]
        write_panel(
            pd.DataFrame(test_rows, columns=PANEL_COLUMNS),
            pd.DataFrame(test_scales),
            bench_root,
            name="benchmarks-test",
            period="test",
            code_commit=COMMIT,
            freeze_digest=bench_freeze.digest,
        )

        # Build a lightweight prepared V2Selection matching the full v2.1 registry for fast CLI execution.
        def one(cell: Cell, config_id: str, level: float) -> tuple[ResultRecord, ...]:
            count = len(synthetic.fold(cell.horizon, 0).test_positions)
            values = np.full(count, level, dtype=np.float64)
            return tuple(
                ResultRecord(
                    cell=cell, config_id=config_id, seed=seed, folds=(0,),
                    predictions=values, labels=np.zeros(count, dtype=np.float64), mask=np.ones(count, dtype=bool),
                )
                for seed in (0, 1, 2)
            )

        pass1: dict[int, tuple[ResultRecord, ...]] = {}
        locks: dict[int, V2HorizonLock] = {}
        pass2: dict[tuple[int, str], tuple[ResultRecord, ...]] = {}
        winners: dict[tuple[int, str], str] = {}
        for horizon in HORIZONS:
            cpi = Cell(horizon=horizon, supervision="cpi_only")
            p1_ids = tuple(row.candidate_id for row in registry.pass1_by_horizon[horizon])
            p1_rows: list[ResultRecord] = []
            for idx, cid in enumerate(p1_ids):
                p1_rows.extend(one(cpi, cid, 0.1 + 0.01 * idx))
            pass1[horizon] = tuple(p1_rows)
            locks[horizon] = V2HorizonLock(
                horizon=horizon,
                by_depth=pass1_lock(evaluations_from_records(
                    pass1[horizon], {0: synthetic.fold(horizon, 0)}, cpi,
                )),
            )
            for case in ("cpi_only", "forecast_all"):
                cell = Cell(horizon=horizon, supervision=case)
                p2_ids = tuple(row.candidate_id for row in registry.pass2_by_cell[(horizon, case)])
                p2_rows: list[ResultRecord] = []
                for idx, cid in enumerate(p2_ids):
                    p2_rows.extend(one(cell, cid, 0.5 + 0.01 * idx))
                pass2[(horizon, case)] = tuple(p2_rows)
                winners[(horizon, case)] = p2_ids[0]
        prepared = V2Selection(
            plan_digest=expected.plan_digest, registry_digest=expected.registry_digest,
            device="cpu", pass1=pass1, pass1_evaluations={}, locks=locks,
            pass2=pass2, pass2_evaluations={}, winners=winners, development_run=True,
        )

        def fake_dispatch(
            jobs: list[tuple[object, ...]], *, workers: int, progress: str | None = None,
        ) -> list[ResultRecord]:
            del workers, progress
            out: list[ResultRecord] = []
            for job in jobs:
                config_id = str(job[4])
                cell = job[3]
                seed = int(job[5])  # type: ignore[arg-type]
                fold_id = int(job[6])  # type: ignore[arg-type]
                level = 0.1 if config_id.endswith("-G15") else 0.9
                count = len(synthetic.fold(cell.horizon, fold_id).test_positions)
                values = np.full(count, level, dtype=np.float64)
                out.append(ResultRecord(
                    cell=cell, config_id=config_id, seed=seed, folds=(fold_id,),  # type: ignore[arg-type]
                    predictions=values, labels=np.zeros(count, dtype=np.float64), mask=np.ones(count, dtype=bool),
                ))
            return out

        return {
            "root": root,
            "synthetic": synthetic,
            "bundle_dir": bundle_dir,
            "bundle": bundle,
            "expect": expect,
            "mase_path": mase_path,
            "bench_root": bench_root,
            "bench_freeze": bench_freeze,
            "registry": registry,
            "expected": expected,
            "prepared": prepared,
            "fake_dispatch": fake_dispatch,
        }

    def _base_argv(self, fx: dict[str, object], out_dir: Path) -> list[str]:
        return [
            "run-v2-validation",
            "--screen", "power",
            "--inputs", str(fx["bundle_dir"]),
            "--v1-freeze", str(V1_FREEZE),
            "--expect", str(fx["expect"]),
            "--mase-reference", str(fx["mase_path"]),
            "--selection", str(out_dir / "selection.json"),
            "--freeze-out", str(out_dir / "freeze.json"),
            "--freeze-id", "registered-validation-2026-12-v2.1",
            "--device", "cpu",
            "--workers", "1",
            "--seconds-per-fit", "1.0",
            "--allow-unregistered-device",
        ]

    def test_benchmark_root_flag_carries_recorded_rows_and_replays(self) -> None:
        import contextlib
        import io
        import os

        from abacus_core.model.artefacts import read_benchmark_freeze
        from abacus_core.recorded_benchmarks import (
            check_benchmark_freeze_matches_tuning,
            load_recorded_benchmarks,
            validation_target_digest,
        )
        from abacus_core.tuning import cli

        fx = self._fixture()
        out_dir = Path(str(fx["root"])) / "out_flag"
        out_dir.mkdir()
        real_loader = load_recorded_benchmarks
        recorded_calls: list[dict[str, object]] = []

        def spy_loader(*args: object, **kwargs: object) -> object:
            recorded_calls.append({"args": args, "kwargs": kwargs})
            return real_loader(*args, **kwargs)  # type: ignore[arg-type]

        buf = io.StringIO()
        clean_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks", side_effect=spy_loader), \
                mock.patch("abacus_core.tuning.power_launch._utc_now", return_value=STARTED), \
                mock.patch("abacus_core.tuning.power_launch._run_v2_search", return_value=fx["prepared"]), \
                mock.patch("abacus_core.tuning.v2_launch._dispatch", fx["fake_dispatch"]), \
                mock.patch("abacus_core.benchmarks.bridge_baseline.bridge_benchmark", side_effect=AssertionError("fitted")), \
                mock.patch("abacus_core.benchmarks.sarima_baseline.SARIMABenchmark.fit", side_effect=AssertionError("fitted")), \
                mock.patch("abacus_core.benchmarks.xgboost_baseline.FullPoolXGBoostBenchmark.fit", side_effect=AssertionError("fitted")), \
                contextlib.redirect_stdout(buf):
            rc = cli.main([*self._base_argv(fx, out_dir), "--benchmark-root", str(fx["bench_root"])])
        self.assertEqual(rc, 0, buf.getvalue())

        loaded = load_frozen(out_dir / "freeze.json")
        v1_benchmarks = load_frozen(V1_FREEZE).benchmarks
        self.assertEqual(len(loaded.benchmarks), 12)
        self.assertEqual(loaded.benchmarks, v1_benchmarks)
        self.assertEqual([b.to_dict() for b in loaded.benchmarks], [b.to_dict() for b in v1_benchmarks])

        # Replay call explicitly passed computed validation target_digest.
        self.assertEqual(len(recorded_calls), 1)
        expected_target_digest = validation_target_digest(fx["bundle"])  # type: ignore[arg-type]
        self.assertEqual(recorded_calls[0]["kwargs"].get("validation_target_digest"), expected_target_digest)

        # Both the synthetic benchmark root and the committed v1 recorded root replay against this v2.1 freeze.
        check_benchmark_freeze_matches_tuning(read_benchmark_freeze(Path(str(fx["bench_root"]))).configs, loaded)
        replayed = load_recorded_benchmarks(
            self.RECORDED_ROOT,
            freeze_digest=read_benchmark_freeze(self.RECORDED_ROOT).digest,
            periods=("validation", "test"),
            tuning_freeze=loaded,
        )
        self.assertEqual(len(replayed.frame("sarima_univariate")), (4608 + 2736) // 6)

    def test_abacus_bench_root_env_default_and_flag_precedence(self) -> None:
        import contextlib
        import io
        import os

        from abacus_core.tuning import cli

        fx = self._fixture()
        v1_benchmarks = load_frozen(V1_FREEZE).benchmarks
        base_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}

        # Env default used when --benchmark-root omitted.
        out_env = Path(str(fx["root"])) / "out_env"
        out_env.mkdir()
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {**base_env, "ABACUS_BENCH_ROOT": str(fx["bench_root"])}, clear=True), \
                mock.patch("abacus_core.tuning.power_launch._utc_now", return_value=STARTED), \
                mock.patch("abacus_core.tuning.power_launch._run_v2_search", return_value=fx["prepared"]), \
                mock.patch("abacus_core.tuning.v2_launch._dispatch", fx["fake_dispatch"]), \
                contextlib.redirect_stdout(buf):
            rc = cli.main(self._base_argv(fx, out_env))
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(load_frozen(out_env / "freeze.json").benchmarks, v1_benchmarks)

        # CLI flag overrides bad ABACUS_BENCH_ROOT.
        out_override = Path(str(fx["root"])) / "out_override"
        out_override.mkdir()
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {**base_env, "ABACUS_BENCH_ROOT": "/no/such/root"}, clear=True), \
                mock.patch("abacus_core.tuning.power_launch._utc_now", return_value=STARTED), \
                mock.patch("abacus_core.tuning.power_launch._run_v2_search", return_value=fx["prepared"]), \
                mock.patch("abacus_core.tuning.v2_launch._dispatch", fx["fake_dispatch"]), \
                contextlib.redirect_stdout(buf):
            rc = cli.main([*self._base_argv(fx, out_override), "--benchmark-root", str(fx["bench_root"])])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(load_frozen(out_override / "freeze.json").benchmarks, v1_benchmarks)

        # Empty ABACUS_BENCH_ROOT fails closed without fitting.
        out_empty = Path(str(fx["root"])) / "out_empty"
        out_empty.mkdir()
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {**base_env, "ABACUS_BENCH_ROOT": ""}, clear=True), \
                mock.patch("abacus_core.tuning.power_launch.run_v21_validation", side_effect=AssertionError("fitted")), \
                contextlib.redirect_stdout(buf):
            rc = cli.main(self._base_argv(fx, out_empty))
        self.assertEqual(rc, 1)
        self.assertIn("ABACUS_BENCH_ROOT", buf.getvalue())

    def test_without_flag_or_env_freeze_bytes_are_unchanged(self) -> None:
        import contextlib
        import io
        import os

        from abacus_core.tuning import cli
        from abacus_core.tuning.power_launch import run_v21_validation
        from abacus_core.tuning.providers import canonical_provider

        fx = self._fixture()
        out_cli = Path(str(fx["root"])) / "out_cli_default"
        out_direct = Path(str(fx["root"])) / "out_direct_default"
        out_cli.mkdir()
        out_direct.mkdir()
        clean_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}

        buf = io.StringIO()
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("abacus_core.tuning.power_launch._utc_now", return_value=STARTED), \
                mock.patch("abacus_core.tuning.power_launch._run_v2_search", return_value=fx["prepared"]), \
                mock.patch("abacus_core.tuning.v2_launch._dispatch", fx["fake_dispatch"]), \
                contextlib.redirect_stdout(buf):
            rc = cli.main(self._base_argv(fx, out_cli))
        self.assertEqual(rc, 0, buf.getvalue())

        with mock.patch("abacus_core.tuning.power_launch._utc_now", return_value=STARTED), \
                mock.patch("abacus_core.tuning.power_launch._run_v2_search", return_value=fx["prepared"]), \
                mock.patch("abacus_core.tuning.v2_launch._dispatch", fx["fake_dispatch"]):
            run_v21_validation(
                canonical_provider(fx["bundle"].inputs),  # type: ignore[attr-defined]
                fx["registry"],  # type: ignore[arg-type]
                seconds_per_fit=1.0,
                workers=1,
                device="cpu",
                selection_path=out_direct / "selection.json",
                freeze_path=out_direct / "freeze.json",
                freeze_id="registered-validation-2026-12-v2.1",
                expected=fx["expected"],  # type: ignore[arg-type]
                mase_reference=MASE,
                bundle=fx["bundle"],  # type: ignore[arg-type]
                benchmarks=(),
                allow_unregistered_device=True,
            )

        self.assertEqual((out_cli / "freeze.json").read_bytes(), (out_direct / "freeze.json").read_bytes())
        self.assertEqual(load_frozen(out_cli / "freeze.json").benchmarks, ())

    def test_altered_panel_wrong_freeze_or_wrong_target_refuses_with_no_fit(self) -> None:
        import contextlib
        import io
        import os
        import shutil

        from abacus_core.model.artefacts import PANEL
        from abacus_core.tuning import cli

        fx = self._fixture()
        root = Path(str(fx["root"]))
        clean_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}

        def copy_bench(name: str) -> Path:
            dest = root / name
            shutil.copytree(Path(str(fx["bench_root"])), dest)
            return dest

        # 1. Altered validation panel byte (canonical CSV forecast change -> panel_digest mismatch).
        root_a = copy_bench("root_a")
        val_csv = root_a / "panels" / "benchmarks-validation" / PANEL
        val_lines = val_csv.read_text(encoding="utf-8").splitlines(keepends=True)
        val_cols = val_lines[1].split(",")
        val_cols[8] = f"{float(val_cols[8]) + 1.0:.17g}"
        val_lines[1] = ",".join(val_cols)
        val_csv.write_text("".join(val_lines), encoding="utf-8")

        # 2. Altered test panel byte (canonical CSV forecast change -> panel_digest mismatch).
        root_b = copy_bench("root_b")
        test_csv = root_b / "panels" / "benchmarks-test" / PANEL
        test_lines = test_csv.read_text(encoding="utf-8").splitlines(keepends=True)
        test_cols = test_lines[1].split(",")
        test_cols[8] = f"{float(test_cols[8]) + 1.0:.17g}"
        test_lines[1] = ",".join(test_cols)
        test_csv.write_text("".join(test_lines), encoding="utf-8")

        # 3. Wrong freeze digest (altered benchmarks/freeze.json -> test panel freeze_digest mismatch).
        root_c = copy_bench("root_c")
        freeze_file = root_c / "benchmarks" / "freeze.json"
        rows = json.loads(freeze_file.read_text(encoding="utf-8"))
        rows[0]["pooled_mse"] += 1.0
        freeze_file.write_text(json.dumps(rows, sort_keys=True) + "\n", encoding="utf-8")

        # 4. Wrong target digest: rebuild a valid bundle whose CPI level moved by 1e-3.
        root_d = copy_bench("root_d")
        bumped_levels = fx["synthetic"].canonical_inputs.levels.copy()  # type: ignore[attr-defined]
        bumped_levels.iloc[45, 0] += 1e-3
        bumped_inputs = replace(fx["synthetic"].canonical_inputs, levels=bumped_levels)  # type: ignore[arg-type,attr-defined]
        bundle_x = root / "bundle_x"
        write_bundle(
            bumped_inputs, records_for(bumped_inputs), bundle_x,
            code_commit=COMMIT, project_root=PROJECT_ROOT, screen=POWER_SCREEN,
        )

        # Root names (root_a..root_d, bundle_x) deliberately share no tokens with the asserted patterns.
        cases = (
            ("altered_val_panel", fx["bundle_dir"], root_a, r"validation panel at .*panel_digest"),
            ("altered_test_panel", fx["bundle_dir"], root_b, r"test panel at .*panel_digest"),
            ("wrong_freeze_digest", fx["bundle_dir"], root_c, r"benchmarks-test: freeze_digest mismatch"),
            (
                "wrong_target_digest",
                bundle_x,
                root_d,
                r"benchmarks-validation: target_digest is [0-9a-f]{64}, not [0-9a-f]{64}",
            ),
        )
        for label, inputs_dir, b_root, pattern in cases:
            with self.subTest(case=label):
                out_dir = root / f"out_{label}"
                out_dir.mkdir()
                argv = [
                    "run-v2-validation",
                    "--screen", "power",
                    "--inputs", str(inputs_dir),
                    "--v1-freeze", str(V1_FREEZE),
                    "--expect", str(fx["expect"]),
                    "--mase-reference", str(fx["mase_path"]),
                    "--selection", str(out_dir / "selection.json"),
                    "--freeze-out", str(out_dir / "freeze.json"),
                    "--freeze-id", "registered-validation-2026-12-v2.1",
                    "--device", "cpu",
                    "--workers", "1",
                    "--seconds-per-fit", "1.0",
                    "--allow-unregistered-device",
                    "--benchmark-root", str(b_root),
                ]
                buf = io.StringIO()
                with mock.patch.dict(os.environ, clean_env, clear=True), \
                        mock.patch("abacus_core.tuning.power_launch.run_v21_validation", side_effect=AssertionError("fitted")), \
                        mock.patch("abacus_core.benchmarks.bridge_baseline.bridge_benchmark", side_effect=AssertionError("fitted")), \
                        mock.patch("abacus_core.benchmarks.sarima_baseline.SARIMABenchmark.fit", side_effect=AssertionError("fitted")), \
                        mock.patch("abacus_core.benchmarks.xgboost_baseline.FullPoolXGBoostBenchmark.fit", side_effect=AssertionError("fitted")), \
                        contextlib.redirect_stdout(buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 1, buf.getvalue())
                self.assertRegex(buf.getvalue(), pattern)
                self.assertFalse((out_dir / "freeze.json").exists())

    def test_consistently_resealed_different_benchmark_root_refuses_with_no_fit(self) -> None:
        import contextlib
        import io
        import os

        import pandas as pd
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.ar_skip import ANNUALISATION
        from abacus_core.model.artefacts import (
            PANEL_COLUMNS,
            read_benchmark_freeze,
            read_panel,
            write_benchmark_freeze,
            write_panel,
        )
        from abacus_core.timing import scoreable_validation_origins
        from abacus_core.tuning import cli

        fx = self._fixture()
        root = Path(str(fx["root"]))
        bundle = fx["bundle"]
        clean_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}

        # Build a valid, consistently resealed benchmark root with a different ("sarima", 6) winner.
        resealed = root / "resealed_bench_root"
        resealed.mkdir()
        real_configs = read_benchmark_freeze(self.RECORDED_ROOT).configs
        swapped = [
            FrozenConfig("sarima", 6, "S99", "f" * 64, 1.23) if (fam, h) == ("sarima", 6) else cfg
            for (fam, h), cfg in real_configs.items()
        ]
        write_benchmark_freeze(resealed, swapped)
        resealed_freeze = read_benchmark_freeze(resealed)

        val_rows = []
        val_scales = []
        cpi_levels = bundle.inputs.levels[bundle.inputs.cpi_node]  # type: ignore[attr-defined]
        for h in HORIZONS:
            trim = scoreable_validation_origins(
                bundle.inputs.folds[h], h, label_bound=bundle.inputs.label_bound,  # type: ignore[attr-defined]
            )
            fold_by_pos = {
                pos: fold.fold_id
                for fold in bundle.inputs.folds[h]  # type: ignore[attr-defined]
                for pos in fold.test_positions
            }
            for pos, origin in zip(trim.positions, trim.origins, strict=True):
                target_val = (ANNUALISATION / h) * (float(cpi_levels.iloc[pos + h]) - float(cpi_levels.iloc[pos]))
                val_rows.append({
                    "model_id": "matched_rw", "case": "cpi_only", "arm": "arm1", "config_id": "matched_rw",
                    "fold_id": fold_by_pos[pos], "h": h, "origin": pd.Timestamp(origin).normalize(),
                    "target_value": target_val, "forecast": target_val + 0.1, "scored": True,
                })
            val_scales.extend({"fold_id": fid, "h": h, "scale": 1.0} for fid in trim.fold_ids)
        write_panel(
            pd.DataFrame(val_rows, columns=PANEL_COLUMNS),
            pd.DataFrame(val_scales),
            resealed,
            name="benchmarks-validation",
            period="validation",
            code_commit=COMMIT,
            freeze_digest=None,
        )
        test_rows = [
            {
                "model_id": model_id, "case": "cpi_only", "arm": "arm1", "config_id": model_id,
                "fold_id": 40, "h": h, "origin": pd.Timestamp("2012-01-31"),
                "target_value": 2.0, "forecast": 2.1, "scored": True,
            }
            for h in HORIZONS
            for model_id in ("matched_rw", "bridge_regression", "sarima_univariate", "xgboost_full_pool")
        ]
        write_panel(
            pd.DataFrame(test_rows, columns=PANEL_COLUMNS),
            pd.DataFrame([{"fold_id": 40, "h": h, "scale": 1.0} for h in HORIZONS]),
            resealed,
            name="benchmarks-test",
            period="test",
            code_commit=COMMIT,
            freeze_digest=resealed_freeze.digest,
        )
        # Confirm the resealed root is internally consistent on its own.
        read_panel(resealed / "panels" / "benchmarks-validation", freeze_digest=None)
        read_panel(resealed / "panels" / "benchmarks-test", freeze_digest=resealed_freeze.digest)

        for screen, extra_args, launcher in (
            ("power", ["--seconds-per-fit", "1.0"], "abacus_core.tuning.power_launch.run_v21_validation"),
            ("original", [], "abacus_core.tuning.v2_launch.run_v2_validation"),
        ):
            with self.subTest(screen=screen):
                out_dir = root / f"out_resealed_{screen}"
                out_dir.mkdir()
                argv = [
                    "run-v2-validation",
                    "--screen", screen,
                    "--inputs", str(fx["bundle_dir"]),
                    "--v1-freeze", str(V1_FREEZE),
                    "--expect", str(fx["expect"]),
                    "--mase-reference", str(fx["mase_path"]),
                    "--selection", str(out_dir / "selection.json"),
                    "--freeze-out", str(out_dir / "freeze.json"),
                    "--freeze-id", "registered-validation-2026-12-v2.1",
                    "--device", "cpu",
                    "--workers", "1",
                    "--allow-unregistered-device",
                    "--benchmark-root", str(resealed),
                    *extra_args,
                ]
                buf = io.StringIO()
                with mock.patch.dict(os.environ, clean_env, clear=True), \
                        mock.patch(launcher, side_effect=AssertionError("fitted")), \
                        mock.patch("abacus_core.benchmarks.bridge_baseline.bridge_benchmark", side_effect=AssertionError("fitted")), \
                        mock.patch("abacus_core.benchmarks.sarima_baseline.SARIMABenchmark.fit", side_effect=AssertionError("fitted")), \
                        mock.patch("abacus_core.benchmarks.xgboost_baseline.FullPoolXGBoostBenchmark.fit", side_effect=AssertionError("fitted")), \
                        contextlib.redirect_stdout(buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 1, buf.getvalue())
                self.assertRegex(buf.getvalue(), r"S99|does not match")
                self.assertFalse((out_dir / "freeze.json").exists())


if __name__ == "__main__":
    unittest.main()
