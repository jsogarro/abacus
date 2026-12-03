"""Part B of the DU-015 power screen: screen switch, registries, freeze, panel ids."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from abacus_core.attribution import ARM_MODEL_IDS
from abacus_core.model.artefacts import panel_model_id
from abacus_core.model.decoder import ZERO_GRAPH_ARM, build_stgnn
from abacus_core.model.edges import EdgeIndex, EdgeKey, RELATION_MACRO_TO_CORPORATE, RELATION_MACRO_TO_MACRO
from abacus_core.model.fold_fit import FoldGraph
from abacus_core.model.loss import TargetScale
from abacus_core.model.run_specs import RunSpec, enumerate_runs
from abacus_core.model.walkforward import run_matrix
from abacus_core.tuning.bundle import fold_graph_from_record, write_bundle
from abacus_core.tuning.cli import expected_context
from abacus_core.tuning.freeze import (
    ExpectedContext,
    FreezeVariant,
    FreezeViolation,
    check_freeze,
    load_frozen,
    write_freeze,
)
from abacus_core.tuning.freeze_build import SELECTION_SEAL_FIELD, build_freeze, selection_seal, write_selection_receipt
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
from abacus_core.tuning.bundle import code_digest
from abacus_core.tuning.freeze import MaseReference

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


def records_for(inputs: CanonicalInputs) -> tuple[GraphRecord, ...]:
    nodes = tuple(inputs.node_ids)
    return tuple(
        GraphRecord(
            floor=floor, fold_id=fold_id, horizon=horizon, reference="synthetic", row_count=12,
            node_set=nodes, candidates=edges, tested=edges, excluded=(), family_size=len(edges),
            p_raw={pair: 0.01 for pair in edges}, q_bh={pair: 0.05 for pair in edges},
            raw_survivors=edges, n_by=len(edges), n_bh_F=len(edges), fallback=False,
            fallback_edges=(), final_edges=edges, estimator="ols", lag_order=1,
            cpi_in_degree=sum(1 for _s, t in edges if t == nodes[0]), isolated_nodes=(),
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
        other = pass1_id(rgat_layers=layers, learning_rate=0.03, weight_decay=3.0, epochs=200)
        return {
            "evaluations": [
                {"candidate_id": winner, "loss": 0.2, "complete": True},
                {"candidate_id": other, "loss": 0.9, "complete": True},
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
                other = pass2_id(
                    rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=lam, df_floor=INITIAL_DF_FLOOR,
                )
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
                        {"candidate_id": g30, "loss": 0.5, "complete": True, "eligible": True},
                        {"candidate_id": other, "loss": 0.8, "complete": True, "eligible": True},
                        {"candidate_id": g15, "loss": 0.3, "complete": True, "eligible": True},
                        {"candidate_id": g20, "loss": 0.6, "complete": True, "eligible": True},
                    ],
                })
        document: dict[str, object] = {
            "plan_digest": v2_search_plan().digest,
            "registry_digest": v21_registry_digest(self.registry),
            "device": "cpu",
            "started_at_utc": STARTED,
            "bundle": {"content_digest": self.bundle.manifest.content_digest},
            "pass1": {str(h): {"trace": lock["1"]["evaluations"], "lock": {"1": lock_winner_1, "2": lock_winner_2}} for h in HORIZONS},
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


class RecordedFreezeStillLoadsTests(unittest.TestCase):
    def test_v1_freeze_digest_and_original_screen(self) -> None:
        record = load_frozen(V1_FREEZE)
        self.assertEqual(record.freeze_digest, V1_FREEZE_DIGEST)
        self.assertIsNone(record.variant)
        specs = frozen_specs(record, {1: (40,)}, cases=("cpi_only",), arms=("arm1",))
        self.assertEqual({spec.screen for spec in specs}, {"original"})
        self.assertTrue(all("screen" not in spec.hyperparameters for spec in specs))


if __name__ == "__main__":
    unittest.main()
