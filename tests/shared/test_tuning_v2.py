"""Arm 1 v2 registry, launchers and variant-aware freeze (DU-020)."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from abacus_core.model.decoder import ZERO_GRAPH_ARM, build_stgnn
from abacus_core.model.fold_fit import V2_EPOCH_CHECKPOINTS, V2_MAX_EPOCHS, NeuralSpec
from abacus_core.model.loss import TargetScale
from abacus_core.model.run_specs import budget_hours
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.tuning.freeze import (
    BenchmarkFreeze,
    ExpectedContext,
    FixedPolicy,
    FreezeVariant,
    FreezeViolation,
    check_freeze,
    load_frozen,
    write_freeze,
)
from abacus_core.tuning.freeze_build import FreezeBuildError
from abacus_core.tuning.freeze_build import SELECTION_SEAL_FIELD, build_freeze, selection_seal, write_selection_receipt
from abacus_core.tuning.oos import frozen_specs
from abacus_core.tuning.protocol import HORIZONS, VALIDATION_FOLD_IDS, Cell, SearchPlan, all_cells
from abacus_core.tuning.providers import CanonicalInputs, SyntheticProvider
from abacus_core.tuning.registry import (
    BASELINE_HEAD_ID, DF_FLOORS, HEAD_PROFILES, INITIAL_DF_FLOOR, NEURAL_PROFILES, registry_digest,
)
from abacus_core.tuning.selection import Evaluation, select_min_mse
from abacus_core.tuning.search import ResultRecord
from abacus_core.tuning.v2_launch import (
    V2_DEFAULT_WORKERS,
    V2_PASS1_FITS,
    V2_PASS2_NEW_SETTINGS,
    V2HorizonLock,
    _records_to_evaluations,
    report_pass1_budget,
    report_pass2_budget,
    run_v2_test,
    run_v2_validation,
    write_v2_panels,
    write_v2_selection,
)
from abacus_core.tuning.v2_registry import (
    NETWORK_POLICY,
    V2Pass1Setting,
    V2Pass2Setting,
    V2Registry,
    build_v2_registry,
    decode_pass1_id,
    pass1_id,
    pass1_lock,
    pass2_id,
    v2_registry_digest,
    v2_search_plan,
)
from abacus_core.tuning.v2_registry import V2_HELD_DROPOUT, V2_HELD_HIDDEN, V2_HELD_LAGS

from abacus_core.tuning.bundle import code_digest, load_bundle, write_bundle
from abacus_core.tuning.graph import GraphRecord
from abacus_core.tuning.cli import expected_context
from abacus_core.tuning.freeze import MaseReference
from abacus_core.model.fold_fit import FoldGraph
from test_tuning_protocol import quarterly_folds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMIT = "0123456789abcdef0123456789abcdef01234567"
FREEZE_ID = "registered-validation-2026-11"
STARTED = "2026-01-01T00:00:00Z"
MASE = MaseReference(
    reference_id="matched_random_walk_in_sample",
    scale_rule="mean_absolute_error_matched_horizon_random_walk_training_window",
    sample_start="2000-01",
    sample_end="2009-12",
    digest="5" * 64,
)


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

V1_FREEZE = Path(__file__).resolve().parents[2] / "verification" / "6a-freeze" / "freeze.json"
V1_FREEZE_DIGEST = "edfda81aac6793ba1289bdf401672a81b6ecde40fd1dea8b4705cd3193f6b0f3"
HEAD = next(row for row in HEAD_PROFILES if row.candidate_id == BASELINE_HEAD_ID)


def _settings() -> dict[tuple[int, str], tuple[object, int]]:
    return {(cell.horizon, cell.supervision): (HEAD, INITIAL_DF_FLOOR) for cell in all_cells()}


def _launch_binding(root: Path, provider: SyntheticProvider, registry: V2Registry) -> dict[str, object]:
    """Bundle, v2 context and output paths for one synthetic launcher call."""
    bundle_path = root / "bundle"
    write_bundle(
        provider.canonical_inputs, records_for(provider.canonical_inputs), bundle_path,
        code_commit=COMMIT, project_root=PROJECT_ROOT,
    )
    expect = root / "expect.json"
    expect.write_text(
        json.dumps({"manifests": {
            "code_digest": code_digest(PROJECT_ROOT),
            "data_digest": "1" * 64,
            "backend_digest": "2" * 64,
            "stationarity_digest": "3" * 64,
            "overlap_pairs_digest": "4" * 64,
        }}),
        encoding="utf-8",
    )
    cells = tuple(
        Cell(horizon=horizon, supervision=case)  # type: ignore[arg-type]
        for horizon, case in sorted(registry.cell_settings)
    )
    try:
        digest = v2_registry_digest(registry)
    except KeyError:
        digest = "ab" * 32
    expected = ExpectedContext(
        policy=FixedPolicy.approved(),
        registry_digest=digest,
        plan_digest=v2_search_plan().digest,
        cells=cells,
        heads={row.candidate_id: row for row in HEAD_PROFILES},
        neural={row.candidate_id: row for row in NEURAL_PROFILES},
        df_floors=DF_FLOORS,
        folds=VALIDATION_FOLD_IDS,
        manifests=expected_context(str(expect)).manifests,
        variant=FreezeVariant(network="v2", network_policy=dict(NETWORK_POLICY)),
        cell_heads={key: head for key, (head, _floor) in registry.cell_settings.items()},
        v2_pass2_ids={
            key: tuple(row.candidate_id for row in registry.pass2_by_cell[key])
            for key in registry.pass2_by_cell
        },
    )
    return {
        "bundle": load_bundle(bundle_path),
        "expected": expected,
        "mase_reference": MASE,
        "selection_path": root / "selection.json",
        "freeze_path": root / "freeze.json",
        "freeze_id": FREEZE_ID,
        "started_at_utc": STARTED,
        "allow_unregistered_device": True,
        "seconds_per_fit": 1.0,
    }


class RegistryCountTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_v2_registry(_settings())

    def test_pass1_is_24_fits_and_216_ids_per_horizon(self) -> None:
        for horizon in HORIZONS:
            rows = self.registry.pass1_by_horizon[horizon]
            self.assertEqual(len(rows), 216)
            self.assertEqual(len({row.base_id for row in rows}), 24)

    def test_pass2_counts_and_lambda_split(self) -> None:
        cpi = self.registry.pass2_by_cell[(1, "cpi_only")]
        forecast = self.registry.pass2_by_cell[(1, "forecast_all")]
        self.assertEqual(len(cpi), 36)
        self.assertEqual(len(forecast), 108)
        self.assertTrue(all(row.lam == 0.0 for row in cpi))
        self.assertEqual({row.lam for row in forecast}, {0.1, 0.2, 0.5})

    def test_eight_cells_no_arm_controls(self) -> None:
        self.assertEqual(len(self.registry.cell_settings), 8)
        self.assertEqual(set(self.registry.cell_settings), {(c.horizon, c.supervision) for c in all_cells()})

    def test_head_and_floor_are_the_builder_arguments(self) -> None:
        for key, (head, floor) in self.registry.cell_settings.items():
            self.assertEqual(head.candidate_id, BASELINE_HEAD_ID)
            self.assertEqual(floor, INITIAL_DF_FLOOR)
            del key

    def test_every_v2_row_passes_the_v2_validator_and_fails_v1(self) -> None:
        row = self.registry.pass1_by_horizon[1][0]
        v2 = NeuralSpec(
            row.learning_rate, V2_HELD_HIDDEN, V2_HELD_DROPOUT, row.epochs,
            network="v2", lags=V2_HELD_LAGS, weight_decay=row.weight_decay,
            rgat_layers=row.rgat_layers,
        )
        self.assertEqual(v2.network, "v2")
        with self.assertRaises(Exception):
            NeuralSpec(row.learning_rate, V2_HELD_HIDDEN, V2_HELD_DROPOUT, row.epochs)

    def test_tie_at_the_same_lr_wd_prefers_the_shorter_checkpoint(self) -> None:
        a = pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20)
        b = pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=40)
        winner = select_min_mse((
            Evaluation(candidate_id=a, loss=0.5, complete=True),
            Evaluation(candidate_id=b, loss=0.5, complete=True),
        ))
        self.assertEqual(winner, a)
        self.assertLess(a, b)

    def test_pass1_lock_is_per_depth(self) -> None:
        rows = (
            Evaluation(candidate_id=pass1_id(rgat_layers=1, learning_rate=0.001, weight_decay=0.1, epochs=20), loss=0.9),
            Evaluation(candidate_id=pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=40), loss=0.2),
            Evaluation(candidate_id=pass1_id(rgat_layers=2, learning_rate=0.01, weight_decay=1.0, epochs=80), loss=0.3),
        )
        lock = pass1_lock(rows)
        self.assertEqual(lock[1][0], 0.003)
        self.assertEqual(lock[1][2], 40)
        self.assertEqual(lock[2][0], 0.01)
        self.assertEqual(lock[2][2], 80)

    def test_v2_plan_digest_differs_from_baseline(self) -> None:
        plan = v2_search_plan()
        self.assertEqual(plan.name, "arm1-v2-light")
        self.assertNotEqual(plan.digest, SearchPlan.baseline().digest)
        with self.assertRaises(ContractViolation):
            plan.validate()
        plan.validate(extra_digests=(plan.digest,))
        base = SearchPlan.baseline()
        other = SearchPlan(
            name="not-a-ladder",
            active=True,
            cells=base.cells,
            rounds=base.rounds,
            finalists_per_cell=base.finalists_per_cell,
            inheritance_map=base.inheritance_map,
            cross_block=base.cross_block,
        )
        with self.assertRaises(ContractViolation):
            other.validate(extra_digests=(other.digest,))

    def test_v1_registry_digest_is_unchanged(self) -> None:
        self.assertEqual(
            registry_digest(),
            "7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb",
        )
        self.assertNotEqual(v2_registry_digest(self.registry), registry_digest())

    def test_workers_default_is_four(self) -> None:
        self.assertEqual(V2_DEFAULT_WORKERS, 4)


class RecordedV1FreezeTests(unittest.TestCase):
    def test_recorded_v1_freeze_still_loads(self) -> None:
        record = load_frozen(V1_FREEZE)
        self.assertEqual(record.freeze_digest, V1_FREEZE_DIGEST)
        self.assertIsNone(record.variant)
        expected = ExpectedContext.approved()
        self.assertEqual(expected.registry_digest, registry_digest())
        self.assertEqual(expected.plan_digest, SearchPlan.baseline().digest)

    def test_frozen_specs_on_the_v1_freeze_stay_v1(self) -> None:
        record = load_frozen(V1_FREEZE)
        specs = frozen_specs(record, {1: (40,)}, cases=("cpi_only",), arms=("arm1", "arm4", "arm5"))
        self.assertEqual({spec.network for spec in specs}, {"v1"})
        self.assertEqual({spec.arm for spec in specs}, {"arm1", "arm4", "arm5"})
        self.assertTrue(all(spec.lags is None for spec in specs))

    def test_v2_context_keeps_the_verified_v1_graphs_and_benchmarks(self) -> None:
        record = load_frozen(V1_FREEZE)
        expected = ExpectedContext.approved(
            variant={"network": "v2", "network_policy": dict(NETWORK_POLICY)},
            v1_freeze_path=V1_FREEZE,
        )
        assert expected.v1_graphs is not None and expected.v1_benchmarks is not None
        self.assertEqual(
            expected.v1_graphs,
            {(item.cell.horizon, item.cell.supervision): item.graph for item in record.cells},
        )
        self.assertEqual(expected.v1_benchmarks, record.benchmarks)


def _tiny_registry() -> V2Registry:
    cell = (1, "cpi_only")
    settings = {cell: (HEAD, INITIAL_DF_FLOOR)}
    pass1 = (
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20),
            base_id="V2A-D1-R003-W01",
            rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20,
        ),
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=20),
            base_id="V2A-D1-R010-W01",
            rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=20,
        ),
    )
    pass2 = (
        V2Pass2Setting(
            candidate_id=pass2_id(rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=30),
            rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=30,
        ),
        V2Pass2Setting(
            candidate_id=pass2_id(rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=0.0, df_floor=30),
            rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=0.0, df_floor=30,
        ),
    )
    return V2Registry(
        cell_settings=settings,
        pass1_by_horizon={1: pass1},
        pass2_by_cell={cell: pass2},
    )


_WORKER_SCRIPT = r"""
import importlib.util, json, sys, tempfile
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
spec = importlib.util.spec_from_file_location("v2_launch_tests", sys.argv[2])
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.registry import BASELINE_HEAD_ID, HEAD_PROFILES, INITIAL_DF_FLOOR
from abacus_core.tuning.v2_launch import run_v2_validation, selection_fingerprint
from abacus_core.tuning.v2_registry import V2Pass1Setting, V2Pass2Setting, V2Registry, pass1_id, pass2_id
HEAD = next(row for row in HEAD_PROFILES if row.candidate_id == BASELINE_HEAD_ID)
cell = (1, "cpi_only")
registry = V2Registry(
    cell_settings={cell: (HEAD, INITIAL_DF_FLOOR)},
    pass1_by_horizon={1: (
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20),
            base_id="V2A-D1-R003-W01", rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20,
        ),
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=20),
            base_id="V2A-D1-R010-W01", rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=20,
        ),
    )},
    pass2_by_cell={cell: (
        V2Pass2Setting(
            candidate_id=pass2_id(rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=30),
            rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=0.0, df_floor=30,
        ),
        V2Pass2Setting(
            candidate_id=pass2_id(rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=0.0, df_floor=30),
            rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=0.0, df_floor=30,
        ),
    )},
)
provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
common = dict(registry=registry, device="cpu", pass1_epochs=20, checkpoints=(20,))
serial_kwargs = dict(common, workers=1)
serial_kwargs.update(harness._launch_binding(Path(tempfile.mkdtemp()), provider, registry))
spawned_kwargs = dict(common, workers=4)
spawned_kwargs.update(harness._launch_binding(Path(tempfile.mkdtemp()), provider, registry))
serial = run_v2_validation(**serial_kwargs)
spawned = run_v2_validation(**spawned_kwargs)
print(json.dumps({
    "serial": selection_fingerprint(serial),
    "spawned": selection_fingerprint(spawned),
    "depths": sorted(serial.locks[1].by_depth),
}))
"""


class V2ScoringTests(unittest.TestCase):
    def test_h1_whole_quarter_trim_changes_the_winner(self) -> None:
        cell = Cell(horizon=1, supervision="cpi_only")
        folds = quarterly_folds(1)[:40]
        records = []
        for candidate_id in ("A", "B"):
            for seed in (0, 1, 2):
                for fold in folds:
                    count = len(fold.test_positions)
                    predictions = np.full(count, 1.0 if candidate_id == "B" else 0.0)
                    mask = np.ones(count, dtype=np.bool_)
                    if fold.fold_id == 39:
                        mask[-1] = False
                        if candidate_id == "A":
                            predictions[:2] = 10.0
                    records.append(ResultRecord(
                        cell=cell, config_id=candidate_id, seed=seed, folds=(fold.fold_id,),
                        predictions=predictions, labels=np.zeros(count), mask=mask,
                    ))
        evaluations = _records_to_evaluations(
            records, {fold.fold_id: fold for fold in folds}, cell,
        )
        self.assertEqual(select_min_mse(evaluations), "A")
        self.assertEqual({item.candidate_id: item.loss for item in evaluations}, {"A": 0.0, "B": 1.0})


class LauncherTests(unittest.TestCase):
    def test_retry_preserves_selection_receipt_and_freeze_before_fitting(self) -> None:
        from abacus_core.experiment_contracts import ContractViolation

        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        binding = _launch_binding(root, provider, registry)
        paths = (root / "selection.json", root / "selection.json.sha256", root / "freeze.json")
        for existing in paths:
            existing.write_bytes(b"original evidence")
            with patch("abacus_core.tuning.v2_launch._dispatch") as dispatch:
                with self.assertRaisesRegex(ContractViolation, "already exists"):
                    run_v2_validation(
                        registry, workers=1, device="cpu", pass1_epochs=20,
                        checkpoints=(20,), **binding,
                    )
                dispatch.assert_not_called()
            self.assertEqual(existing.read_bytes(), b"original evidence")
            self.assertTrue(all(not path.exists() for path in paths if path != existing))
            existing.unlink()

    def test_cuda_pilot_and_fits_spawn_even_with_one_worker(self) -> None:
        from contextlib import contextmanager
        from abacus_core.tuning.v2_launch import _dispatch

        active = []

        @contextmanager
        def determinism(device):
            self.assertEqual(device, "cuda")
            active.append(True)
            yield
            active.pop()

        def spawned(fn, jobs, workers):
            self.assertTrue(active)
            self.assertEqual(workers, 1)
            return iter([2.0])

        with patch("abacus_core.model.device.cuda_determinism", determinism), \
                patch("abacus_core.model.walkforward._map_spawned", side_effect=spawned) as spawn, \
                patch("abacus_core.tuning.v2_launch._run_v2_job") as local:
            for kind in ("pilot", "checkpoints", "spec"):
                self.assertEqual(_dispatch([(kind, None, "cuda")], workers=1), [2.0])
            self.assertEqual(spawn.call_count, 3)
            local.assert_not_called()
        self.assertFalse(active)

    def test_fit_progress_prints_the_first_stride_and_last_fit(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from abacus_core.tuning.v2_launch import _report_fit_progress

        buffer = StringIO()
        with redirect_stdout(buffer):
            for done in range(1, 1001):
                _report_fit_progress("Pass 2 h=12 forecast_all", done, 1000)
        self.assertEqual(
            buffer.getvalue().splitlines(),
            [
                "Pass 2 h=12 forecast_all: 1/1000 fits",
                "Pass 2 h=12 forecast_all: 500/1000 fits",
                "Pass 2 h=12 forecast_all: 1000/1000 fits",
            ],
        )

    def test_dispatch_prints_the_cell_and_fit_count(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from abacus_core.tuning.v2_launch import _dispatch

        buffer = StringIO()
        with patch("abacus_core.tuning.v2_launch._run_v2_job", side_effect=lambda job: job), \
                redirect_stdout(buffer):
            finished = _dispatch(
                [("fit", None, "cpu"), ("fit", None, "cpu")],
                workers=1,
                progress="Pass 2 h=1 cpi_only",
            )
        self.assertEqual(len(finished), 2)
        self.assertEqual(
            buffer.getvalue().splitlines(),
            [
                "Pass 2 h=1 cpi_only: starting 2 fits",
                "Pass 2 h=1 cpi_only: 1/2 fits",
                "Pass 2 h=1 cpi_only: 2/2 fits",
            ],
        )

    def test_notebook_v2_cell_calls_validation_only_when_enabled(self) -> None:
        import os

        notebook = json.loads((PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb").read_text())
        source = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "t6a-v2-run")
        options = {"bundle": object(), "expected": object()}
        with patch("abacus_core.tuning.v2_launch.run_v2_validation") as launch, \
                patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="registry") as registry:
            with patch.dict(os.environ, {"ABACUS_6A_NETWORK": "v1"}):
                exec(source, {})
            launch.assert_not_called()
            with patch.dict(os.environ, {"ABACUS_6A_NETWORK": "v2", "ABACUS_6A_FULL": "1"}):
                exec(source, {})
            launch.assert_not_called()
            enabled = os.environ.copy()
            enabled["ABACUS_6A_NETWORK"] = "v2"
            enabled.pop("ABACUS_6A_FULL", None)
            with patch.dict(os.environ, enabled, clear=True):
                with self.assertRaisesRegex(RuntimeError, "setup cell"):
                    exec(source, {})
                exec(source, {"v2_cell_settings": {}, "v2_validation_options": options})
            registry.assert_called_once_with({})
            launch.assert_called_once_with("registry", **options)
        exe = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "t6a-exe-run")
        self.assertIn("authorize_v2_test", exe)
        self.assertIn("run_v2_test", exe)
        self.assertIn('panel_model_id("v2", t6a_arm)', exe)

    def test_v2_context_requires_explicit_metadata_without_loading_a_default(self) -> None:
        with patch("abacus_core.tuning.freeze.load_frozen") as load, \
                self.assertRaisesRegex(FreezeViolation, "explicit v1"):
            ExpectedContext.approved(variant={"network": "v2"})
        load.assert_not_called()

    def test_stale_expected_source_stops_before_fitting(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        with tempfile.TemporaryDirectory() as root:
            binding = _launch_binding(Path(root), provider, registry)
            expected = binding["expected"]
            binding["expected"] = replace(
                expected, manifests=replace(expected.manifests, code_digest="0" * 64),
            )
            with patch("abacus_core.tuning.runner.ProviderStagedRunner.run_checkpoints") as fit, \
                    self.assertRaisesRegex(ContractViolation, "expected context has another source digest"):
                run_v2_validation(registry, workers=1, device="cpu", **binding)
            fit.assert_not_called()

    def test_bundle_source_mismatch_stops_before_fitting(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        with tempfile.TemporaryDirectory() as root:
            binding = _launch_binding(Path(root), provider, registry)
            bundle = binding["bundle"]
            binding["bundle"] = replace(
                bundle, manifest=replace(bundle.manifest, code_digest="0" * 64),
            )
            with patch("abacus_core.tuning.runner.ProviderStagedRunner.run_checkpoints") as fit, \
                    self.assertRaisesRegex(ContractViolation, "another source tree"):
                run_v2_validation(registry, workers=1, device="cpu", **binding)
            fit.assert_not_called()

    def test_registered_run_requires_the_full_validation_fold_set(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        with tempfile.TemporaryDirectory() as root:
            binding = _launch_binding(Path(root), provider, registry)
            binding["allow_unregistered_device"] = False
            with patch("abacus_core.tuning.runner.ProviderStagedRunner.run_checkpoints") as fit, \
                    self.assertRaisesRegex(ContractViolation, "40 registered validation folds"):
                run_v2_validation(registry, workers=1, device="cuda", **binding)
            fit.assert_not_called()

    def test_registered_run_rejects_short_schedule_and_reduced_registry_before_fitting(self) -> None:
        source = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        folds = quarterly_folds(1)[:40]
        provider = Mock()
        provider.fold_ids.return_value = VALIDATION_FOLD_IDS
        provider.fold.side_effect = lambda _horizon, fold_id: folds[fold_id]
        with tempfile.TemporaryDirectory() as root:
            binding = _launch_binding(Path(root), source, registry)
            binding["allow_unregistered_device"] = False
            for epochs, checkpoints, reason in (
                (20, (20,), "full checkpoint schedule"),
                (V2_MAX_EPOCHS, V2_EPOCH_CHECKPOINTS, "missing an approved cell"),
            ):
                with self.subTest(reason=reason), \
                        patch("abacus_core.tuning.v2_launch.canonical_provider", return_value=provider), \
                        self.assertRaisesRegex(ContractViolation, reason):
                    run_v2_validation(
                        registry, workers=1, device="cuda", pass1_epochs=epochs,
                        checkpoints=checkpoints, **binding,
                    )
        provider.fold_inputs.assert_not_called()

    def test_registered_run_rejects_changed_fit_field_with_same_candidate_id(self) -> None:
        source = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        approved = build_v2_registry(_settings())
        row = approved.pass1_by_horizon[1][0]
        altered = replace(
            approved,
            pass1_by_horizon={
                **approved.pass1_by_horizon,
                1: (replace(row, learning_rate=row.learning_rate * 2), *approved.pass1_by_horizon[1][1:]),
            },
        )
        folds = {horizon: quarterly_folds(horizon)[:40] for horizon in HORIZONS}
        provider = Mock()
        provider.fold_ids.return_value = VALIDATION_FOLD_IDS
        provider.fold.side_effect = lambda horizon, fold_id: folds[horizon][fold_id]
        with tempfile.TemporaryDirectory() as root:
            binding = _launch_binding(Path(root), source, approved)
            binding["allow_unregistered_device"] = False
            with patch("abacus_core.tuning.v2_launch.canonical_provider", return_value=provider), \
                    self.assertRaisesRegex(ContractViolation, "differs from the approved search table"):
                run_v2_validation(altered, workers=1, device="cuda", **binding)
        provider.fold_inputs.assert_not_called()

    def test_registered_run_rejects_truncated_quarter_before_fitting(self) -> None:
        source = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = build_v2_registry(_settings())
        folds = {horizon: quarterly_folds(horizon)[:40] for horizon in HORIZONS}
        first = folds[1][0]
        folds[1] = (replace(first, test_positions=first.test_positions[:2]), *folds[1][1:])
        provider = Mock()
        provider.fold_ids.return_value = VALIDATION_FOLD_IDS
        provider.fold.side_effect = lambda horizon, fold_id: folds[horizon][fold_id]
        with tempfile.TemporaryDirectory() as root:
            binding = _launch_binding(Path(root), source, registry)
            binding["allow_unregistered_device"] = False
            with patch("abacus_core.tuning.v2_launch.canonical_provider", return_value=provider), \
                    self.assertRaisesRegex(ContractViolation, "not a registered quarter"):
                run_v2_validation(registry, workers=1, device="cuda", **binding)
        provider.fold_inputs.assert_not_called()

    def test_workers_one_and_four_agree(self) -> None:
        # Spawn refuses a `python file.py` __main__ (the required-suite runner).
        # Drive both worker counts from `python -c`, as test_model_device does.
        done = subprocess.run(
            [sys.executable, "-c", _WORKER_SCRIPT, json.dumps(sys.path), str(Path(__file__))],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["serial"], out["spawned"])
        self.assertEqual(out["depths"], [1])

    def test_pass1_budget_divides_11520_fits_by_workers(self) -> None:
        report = report_pass1_budget(seconds_per_fit=200.0, workers=4)
        self.assertEqual(report["fits"], float(V2_PASS1_FITS))
        self.assertEqual(report["epochs"], 200.0)
        self.assertEqual(report["hours"], budget_hours(V2_PASS1_FITS, 200.0) / 4)

    def test_pass2_budget_is_568_settings_only_after_the_lock(self) -> None:
        registry = build_v2_registry(_settings())
        with self.assertRaises(ContractViolation):
            report_pass2_budget(registry, {}, {h: tuple(range(40)) for h in HORIZONS})
        locks = {
            horizon: V2HorizonLock(horizon, {
                1: (0.003, 0.1, 200, "V2A-D1-R003-W01-E200"),
                2: (0.003, 0.1, 200, "V2A-D2-R003-W01-E200"),
            })
            for horizon in HORIZONS
        }
        fold_ids = {horizon: tuple(range(40)) for horizon in HORIZONS}
        report = report_pass2_budget(
            registry, locks, fold_ids, seconds_per_fit=200.0, workers=4,
        )
        self.assertEqual(report["settings"], float(V2_PASS2_NEW_SETTINGS))
        self.assertEqual(report["fits"], float(V2_PASS2_NEW_SETTINGS * 120))
        self.assertEqual(report["hours"], budget_hours(V2_PASS2_NEW_SETTINGS * 120, 200.0) / 4)
        half = report_pass2_budget(
            registry,
            {horizon: V2HorizonLock(horizon, {1: (0.003, 0.1, 100, "a"), 2: (0.003, 0.1, 100, "b")}) for horizon in HORIZONS},
            fold_ids, seconds_per_fit=200.0, workers=4,
        )
        self.assertEqual(half["hours"], budget_hours(V2_PASS2_NEW_SETTINGS * 120, 200.0) / 4 / 2)

    def test_pass2_is_not_queued_before_the_lock(self) -> None:
        tiny = _tiny_registry()
        registry = V2Registry(
            cell_settings=tiny.cell_settings,
            pass1_by_horizon=tiny.pass1_by_horizon,
            pass2_by_cell={(3, "cpi_only"): tiny.pass2_by_cell[(1, "cpi_only")]},
        )
        provider = SyntheticProvider(horizons=(1, 3), folds_per_horizon=1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        with self.assertRaises(ContractViolation) as caught:
            run_v2_validation(
                registry, workers=1, device="cpu",
                pass1_epochs=20, checkpoints=(20,),
                **_launch_binding(Path(temporary.name), provider, registry),
            )
        self.assertIn("before its Pass 1 lock", str(caught.exception))

    def test_validation_writes_the_sealed_selection_and_the_freeze(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        binding = _launch_binding(root, provider, registry)
        copied = BenchmarkFreeze(
            benchmark_id="bridge", horizon=1, status="not_evaluated",
            candidate_id=None, detail="copied from the v1 freeze", results_digest=None,
        )
        expected = replace(binding["expected"], v1_benchmarks=(copied,))  # type: ignore[type-arg]
        with patch("abacus_core.tuning.v2_launch._pilot_seconds") as pilot:
            selection = run_v2_validation(
                registry, workers=1, device="cpu",
                pass1_epochs=20, checkpoints=(20,),
                **{**binding, "expected": expected},
            )
        pilot.assert_not_called()
        path = root / "selection.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(document[SELECTION_SEAL_FIELD], selection_seal(document))
        self.assertEqual(document["plan_digest"], expected.plan_digest)
        self.assertEqual(document["registry_digest"], expected.registry_digest)
        self.assertTrue(document["development_run"])
        self.assertFalse(document["registered_device"])
        receipt = (root / "selection.json.sha256").read_text(encoding="ascii")
        self.assertEqual(len(receipt.split()[0]), 64)
        self.assertIn("1", document["pass1"])
        cell = document["selections"][0]
        self.assertEqual(cell["candidate_id"], selection.winners[(1, "cpi_only")])
        self.assertEqual(cell["lock"]["1"]["winner"], selection.locks[1].by_depth[1][3])
        loaded = load_frozen(root / "freeze.json")
        self.assertEqual(loaded.benchmarks, (copied,))
        self.assertIsNotNone(loaded.variant)
        check = check_freeze(loaded, expected)
        self.assertTrue(check.ok, check.reasons)

    def test_pilot_is_timed_when_the_caller_supplies_no_seconds(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        binding = _launch_binding(Path(temporary.name), provider, registry)
        binding.pop("started_at_utc")
        with patch("abacus_core.tuning.v2_launch._utc_now", return_value=STARTED) as clock:
            def pilot_after_clock(*_args, **_kwargs):
                clock.assert_called_once()
                return 4.0

            with patch("abacus_core.tuning.v2_launch._pilot_seconds", side_effect=pilot_after_clock) as pilot, \
                    patch("abacus_core.tuning.v2_launch.print") as printed:
                run_v2_validation(
                    registry, workers=1, device="cpu",
                    pass1_epochs=20, checkpoints=(20,),
                    **{**binding, "seconds_per_fit": None},
                )
        pilot.assert_called_once()
        text = " ".join(str(call.args[0]) for call in printed.call_args_list)
        self.assertIn("budget_hours=", text)
        self.assertEqual(json.loads(binding["selection_path"].read_text())["started_at_utc"], STARTED)

    def test_panel_write_uses_panel_model_id(self) -> None:
        import pandas as pd

        from abacus_core.model.walkforward import EnsembleForecast

        origin = pd.Timestamp("2010-01-31")
        forecast = EnsembleForecast(
            case="cpi_only", arm="arm4", horizon=1, fold_id=0, origin=origin,
            target_date=origin + pd.offsets.MonthEnd(1), seeds=(0,),
            per_seed=(1.0,), mean=1.0, sd=0.0, spread=0.0,
        )
        targets = {1: pd.DataFrame({"origin": [origin], "target_value": [2.0]})}
        mase = pd.DataFrame({"fold_id": [0], "h": [1], "scale": [1.0]})
        with patch("abacus_core.model.artefacts.write_panel", return_value=Path("panels")) as writer:
            written = write_v2_panels(
                (forecast,), targets, mase, Path("."),
                code_commit="a" * 40, freeze_digest="b" * 64, period="test",
                config_id="b" * 64,
            )
        self.assertEqual(written, {"arm4": Path("panels")})
        self.assertEqual(writer.call_args.kwargs["name"], "stgnn-v2-arm4")
        panel = writer.call_args.args[0]
        self.assertEqual(set(panel["model_id"]), {"stgnn-v2-arm4"})


class V2FreezeRoundTripTests(unittest.TestCase):
    def test_legacy_v2_selection_without_development_marker_is_refused(self) -> None:
        selection = self._selection()
        selection["device"] = "cuda"
        del selection["development_run"]
        with self.assertRaisesRegex(FreezeBuildError, "must record development_run"):
            self._build_document(selection)

    def test_cuda_development_selection_stays_test_only_when_rebuilt(self) -> None:
        selection = self._selection()
        selection["device"] = "cuda"
        record = self._build_document(selection)
        self.assertTrue(record.test_only)

    def _build_document(self, selection):
        selection[SELECTION_SEAL_FIELD] = selection_seal(selection)
        next_index = getattr(self, "_selection_count", 0) + 1
        self._selection_count = next_index
        path = self.root / f"selection-{next_index}.json"
        path.write_text(json.dumps(selection) + "\n")
        write_selection_receipt(path, STARTED)
        return build_freeze(
            self.bundle, selection, self.expected, freeze_id=FREEZE_ID,
            mase_reference=MASE, selection_path=path,
        )

    def test_missing_diverged_rows_are_rejected_in_both_passes(self) -> None:
        for stage in ("pass1", "pass2"):
            with self.subTest(stage=stage):
                selection = self._selection()
                selection["device"] = "cuda"
                if stage == "pass1":
                    # Remove the same row everywhere so only the approved table detects it.
                    removed = selection["pass1"]["1"]["lock"]["1"]["evaluations"].pop()
                    for block in selection["pass1"].values():
                        block["rows"] = [row for row in block["rows"]
                                         if row["candidate_id"] != removed["candidate_id"]]
                else:
                    selection["selections"][0]["trace"].pop()
                with self.assertRaisesRegex(FreezeBuildError, "rows differ from the approved table"):
                    self._build_document(selection)

    def test_pass1_summary_cannot_disagree_with_the_lock(self) -> None:
        selection = self._selection()
        selection["device"] = "cuda"
        selection["pass1"]["1"]["rows"].pop()
        with self.assertRaisesRegex(FreezeBuildError, "Pass 1 rows disagree"):
            self._build_document(selection)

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
            code_commit=COMMIT, project_root=PROJECT_ROOT,
        )
        self.bundle = load_bundle(self.bundle_path)
        self.cell_settings = _settings()
        self.registry = build_v2_registry(self.cell_settings)
        self.expected = ExpectedContext.approved(
            variant={"network": "v2", "network_policy": NETWORK_POLICY},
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
        return {
            "evaluations": [
                {"candidate_id": row.candidate_id,
                 "loss": 0.2 if row.candidate_id == winner else None,
                 "complete": row.candidate_id == winner}
                for row in self.registry.pass1_by_horizon[1]
                if row.rgat_layers == decode_pass1_id(winner)[0]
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
                winner = pass2_id(
                    rgat_layers=1, lags=3, hidden=8, dropout=0.0, lam=lam, df_floor=INITIAL_DF_FLOOR,
                )
                cells.append({
                    "cell_id": Cell(horizon=horizon, supervision=case).cell_id,
                    "horizon": horizon,
                    "supervision": case,
                    "candidate_id": winner,
                    "head_id": BASELINE_HEAD_ID,
                    "neural_id": winner,
                    "lambda_weight": lam,
                    "df_floor": INITIAL_DF_FLOOR,
                    "lock": lock,
                    "trace": [
                        {"candidate_id": row.candidate_id,
                         "loss": 0.4 if row.candidate_id == winner else None,
                         "complete": row.candidate_id == winner,
                         "eligible": row.candidate_id == winner}
                        for row in self.registry.pass2_by_cell[(horizon, case)]
                    ],
                })
        document: dict[str, object] = {
            "plan_digest": v2_search_plan().digest,
            "registry_digest": v2_registry_digest(self.registry),
            "device": "cpu",
            "development_run": True,
            "started_at_utc": STARTED,
            "bundle": {"content_digest": self.bundle.manifest.content_digest},
            "pass1": {str(h): {"rows": [
                {**row, "eligible": row["complete"]}
                for trace in lock.values() for row in trace["evaluations"]
            ], "lock": lock} for h in HORIZONS},
            "selections": cells,
        }
        document[SELECTION_SEAL_FIELD] = selection_seal(document)
        return document

    def _written_selection(self) -> Path:
        selection = self._selection()
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        return path

    def test_graph_provenance_is_the_v1_cell_when_the_digests_match(self) -> None:
        path = self._written_selection()
        built = build_freeze(
            self.bundle, self._selection(), self.expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        copied = {
            (item.cell.horizon, item.cell.supervision): item.graph
            for item in built.cells
        }
        expected = replace(self.expected, v1_graphs=copied)
        again = self.root / "selection-again.json"
        again.write_bytes(path.read_bytes())
        write_selection_receipt(again, STARTED)
        recorded = build_freeze(
            self.bundle, self._selection(), expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=again,
        )
        for item in recorded.cells:
            self.assertIs(item.graph, copied[(item.cell.horizon, item.cell.supervision)])

    def test_graph_provenance_refuses_a_bundle_that_is_not_the_v1_cell(self) -> None:
        path = self._written_selection()
        built = build_freeze(
            self.bundle, self._selection(), self.expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        copied = {
            (item.cell.horizon, item.cell.supervision): replace(
                item.graph, final_digest="ab" * 32,
            )
            for item in built.cells
        }
        expected = replace(self.expected, v1_graphs=copied)
        blocked = self.root / "selection-blocked.json"
        blocked.write_bytes(path.read_bytes())
        write_selection_receipt(blocked, STARTED)
        with self.assertRaises(FreezeBuildError) as caught:
            build_freeze(
                self.bundle, self._selection(), expected,
                freeze_id=FREEZE_ID, mase_reference=MASE,
                allow_unregistered_device=True, selection_path=blocked,
            )
        self.assertIn("not the v1 cell's graph", str(caught.exception))

    def test_round_trip_through_build_freeze(self) -> None:
        selection = self._selection()
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        record = build_freeze(
            self.bundle, selection, self.expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        self.assertTrue(record.test_only)
        self.assertIsNotNone(record.variant)
        out = self.root / "freeze.json"
        write_freeze(record, out)
        loaded = load_frozen(out)
        self.assertEqual(loaded.freeze_digest, record.freeze_digest)
        check = check_freeze(loaded, self.expected)
        self.assertTrue(check.ok, check.reasons)
        specs = frozen_specs(loaded, {1: (40,)}, cases=("cpi_only", "forecast_all"), arms=("arm1", "arm4", "arm5"))
        self.assertEqual({spec.network for spec in specs}, {"v2"})
        self.assertTrue(all(spec.lags == 3 for spec in specs))
        self.assertTrue(all(spec.rgat_layers == 1 for spec in specs))
        self.assertTrue(all(spec.weight_decay == 0.1 for spec in specs))
        self.assertEqual({spec.arm for spec in specs}, {"arm1", "arm4", "arm5"})
        arm1 = next(spec for spec in specs if spec.arm == "arm1" and spec.horizon == 1 and spec.case == "cpi_only")
        arm5 = next(spec for spec in specs if spec.arm == "arm5" and spec.horizon == 1 and spec.case == "cpi_only")
        self.assertEqual(arm1.hyperparameters, {**arm5.hyperparameters})

    def test_a_valid_head_from_another_cell_is_refused(self) -> None:
        selection = self._selection()
        selection["device"] = "cuda"
        record = self._build_document(selection)
        cell = record.cells[0].cell
        different = next(head for head in HEAD_PROFILES if head != record.cells[0].selected.head)
        heads = dict(self.expected.cell_heads or {})
        heads[(cell.horizon, cell.supervision)] = different
        checked = check_freeze(record, replace(self.expected, cell_heads=heads))
        self.assertFalse(checked.ok)
        self.assertTrue(any("head differs from the frozen v1 cell head" in reason for reason in checked.reasons))

    def test_a_horizon_whose_locks_differ_is_refused(self) -> None:
        from dataclasses import replace

        from abacus_core.tuning.freeze import SelectionTrace

        selection = self._selection()
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        record = build_freeze(
            self.bundle, selection, self.expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        forecast = next(
            item for item in record.cells
            if item.cell.horizon == 1 and item.cell.supervision == "forecast_all"
        )
        assert forecast.lock is not None
        current = forecast.lock[2]
        other = pass1_id(rgat_layers=2, learning_rate=0.01, weight_decay=1.0, epochs=80)
        alt = SelectionTrace(
            evaluations=(
                Evaluation(candidate_id=other, loss=0.1, complete=True),
                Evaluation(candidate_id=current.winner, loss=0.9, complete=True),
            ),
            winner=other,
        )
        changed = replace(forecast, lock={**forecast.lock, 2: alt})
        cells = tuple(changed if item.cell == forecast.cell else item for item in record.cells)
        check = check_freeze(replace(record, cells=cells), self.expected)
        self.assertFalse(check.ok)
        self.assertTrue(any("locks differ" in reason for reason in check.reasons), check.reasons)
        scale = TargetScale(__import__("torch").zeros(2), __import__("torch").ones(2))
        model = build_stgnn(
            network="v2", in_features=6, horizon=1, hidden=8, dropout=0.0,
            target_nodes=(0, 1), scale=scale, arm=ZERO_GRAPH_ARM, lags=3, rgat_layers=1,
        )
        self.assertTrue(model.zero_graph)

    def test_run_v2_test_asks_for_the_final_graph_before_any_fit(self) -> None:
        selection = self._selection()
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        record = build_freeze(
            self.bundle, selection, self.expected,
            freeze_id=FREEZE_ID, mase_reference=MASE,
            allow_unregistered_device=True, selection_path=path,
        )
        freeze_path = self.root / "freeze.json"
        write_freeze(record, freeze_path)

        def inputs_for(key: object) -> object:
            raise AssertionError(f"fitted before the gate: {key}")

        with (
            patch(
                "abacus_core.tuning.freeze.require_frozen",
                side_effect=lambda record, expected: record,
            ),
            patch(
                "abacus_core.tuning.freeze.require_test_graph_access",
                side_effect=FreezeViolation("no final graph publication"),
            ) as gate,
            patch("abacus_core.tuning.cli.expected_context", return_value=self.expected),
        ):
            with self.assertRaisesRegex(FreezeViolation, "final graph"):
                run_v2_test(
                    str(freeze_path), str(self._expect()), {1: (40,)}, inputs_for,
                    cases=("cpi_only",),
                )
        self.assertEqual(gate.call_count, 1)

    def test_run_v2_test_fits_each_floor_batch_with_its_head(self) -> None:
        from abacus_core.model.run_specs import RunSpec

        def spec(floor: int) -> RunSpec:
            return RunSpec(
                horizon=1, fold_id=40, arm="arm1", case="cpi_only", seed=0, lam=0.0,
                df_floor=floor,
            )

        specs = (spec(15), spec(30))
        seen: list[tuple[object, int, tuple[int, int]]] = []

        def inputs_for(key: object, floor: int, head: tuple[int, int]) -> object:
            seen.append((key, floor, head))
            return object()

        def matrix(batch, batch_inputs, record, expected, **kwargs):
            batch_inputs((batch[0].horizon, batch[0].fold_id, batch[0].arm))
            return tuple(type("Fit", (), {"spec": item})() for item in batch)

        with patch(
            "abacus_core.tuning.v2_launch.authorize_v2_test",
            return_value=(type("Record", (), {"policy": type("P", (), {"oos_seeds": (0,)})()})(), object(), specs),
        ), patch("abacus_core.tuning.oos.run_frozen_matrix", side_effect=matrix):
            fits = run_v2_test(
                "freeze.json", "expect.json", {1: (40,)}, inputs_for, cases=("cpi_only",),
            )
        self.assertEqual([fit.spec.df_floor for fit in fits], [15, 30])
        head = (specs[0].short_lag_count, specs[0].volatility_window)
        self.assertEqual(seen, [
            ((1, 40, "arm1"), 15, head),
            ((1, 40, "arm1"), 30, head),
        ])

    def test_run_v2_validation_command_requires_its_files_and_fits_nothing(self) -> None:
        from abacus_core.tuning import cli

        for argv in (
            ["run-v2-validation"],
            ["run-v2-validation", "--inputs", "bundle", "--device", "cuda"],
        ):
            with self.subTest(argv=argv):
                with patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        cli.main(argv)
                self.assertEqual(raised.exception.code, 2)
        buffer = io.StringIO()
        with patch("abacus_core.tuning.v2_launch.run_v2_validation", side_effect=AssertionError("fitted")):
            with redirect_stdout(buffer):
                exit_code = cli.main([
                    "run-v2-validation",
                    "--inputs", str(Path(tempfile.gettempdir()) / "no-such-v2-bundle"),
                    "--v1-freeze", "v1.json",
                    "--expect", "expect.json",
                    "--mase-reference", "mase.json",
                    "--selection", "selection.json",
                    "--freeze-out", "freeze.json",
                    "--freeze-id", "v2",
                    "--device", "cuda",
                ])
        self.assertEqual(exit_code, 1)
        self.assertIn("the input bundle is unusable", buffer.getvalue())

    def test_power_screen_commands_name_their_launchers_and_fit_nothing(self) -> None:
        from abacus_core.tuning import cli

        missing = str(Path(tempfile.gettempdir()) / "no-such-power-bundle")
        buffer = io.StringIO()
        with patch("abacus_core.tuning.power_launch.run_v21_validation", side_effect=AssertionError("fitted")):
            with redirect_stdout(buffer):
                exit_code = cli.main([
                    "run-v2-validation", "--screen", "power",
                    "--inputs", missing, "--v1-freeze", "v1.json", "--expect", "expect.json",
                    "--mase-reference", "mase.json", "--selection", "selection.json",
                    "--freeze-out", "freeze.json", "--freeze-id", "v2.1",
                    "--device", "cuda", "--seconds-per-fit", "1",
                ])
        self.assertEqual(exit_code, 1)
        self.assertIn("the input bundle is unusable", buffer.getvalue())
        buffer = io.StringIO()
        with patch("abacus_core.tuning.power_launch.run_v11_validation", side_effect=AssertionError("fitted")):
            with redirect_stdout(buffer):
                exit_code = cli.main([
                    "run-validation", "--screen", "power", "--inputs", missing,
                    "--device", "cuda", "--output", "selection.json",
                ])
        self.assertEqual(exit_code, 1)
        self.assertIn("--screen power needs", buffer.getvalue())

    def test_missing_pass1_block_is_refused(self) -> None:
        selection = self._selection()
        del selection["pass1"]
        selection[SELECTION_SEAL_FIELD] = selection_seal(selection)
        path = self.root / "selection.json"
        path.write_bytes((json.dumps(selection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, STARTED)
        with self.assertRaisesRegex(Exception, "Pass 1"):
            build_freeze(
                self.bundle, selection, self.expected,
                freeze_id=FREEZE_ID, mase_reference=MASE,
                allow_unregistered_device=True, selection_path=path,
            )
