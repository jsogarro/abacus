"""Tests for M3: ABACUS_6A_SENTINEL mode, v2_launch.sentinel_jobs/run_v2_sentinel, and job_records compare."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.fold_fit import (
    V2_APPROVED_DROPOUTS,
    V2_APPROVED_EPOCHS,
    V2_APPROVED_LAGS,
    V2_APPROVED_LEARNING_RATES,
    V2_APPROVED_RGAT_LAYERS,
    V2_APPROVED_WEIGHT_DECAYS,
    V2_APPROVED_WIDTHS,
    FoldGraph,
    HeadSpec,
    NeuralSpec,
)
from abacus_core.model.run_specs import VALIDATION_SEEDS
from abacus_core.tuning import job_records, v2_launch
from abacus_core.tuning.bundle import LoadedBundle, load_bundle, write_bundle
from abacus_core.tuning.graph import GraphRecord
from abacus_core.tuning.job_records import job_identity, job_key, write_job_record
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import CanonicalInputs, SyntheticProvider
from abacus_core.tuning.search import ResultRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_COMMIT = "0123456789abcdef0123456789abcdef01234567"
BUNDLE_DIGEST = "a" * 64
CODE_DIGEST = "b" * 64
DEVICE_CLASS = '{"device":"cpu","torch":"2.8.0"}'


def _graph_pairs(graph: FoldGraph, nodes: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((nodes[src], nodes[dst]) for src, dst in graph.edge_index.t().tolist())


def _graph_records_for(inputs: CanonicalInputs) -> tuple[GraphRecord, ...]:
    nodes = tuple(inputs.node_ids)
    return tuple(
        GraphRecord(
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
            cpi_in_degree=sum(1 for _src, dst in edges if dst == nodes[0]),
            isolated_nodes=(),
        )
        for horizon, fold_id, floor in sorted(inputs.graphs)
        for edges in (_graph_pairs(inputs.graphs[(horizon, fold_id, floor)], nodes),)
    )


def _write_synthetic_bundle(bundle_dir: Path, provider: SyntheticProvider) -> LoadedBundle:
    write_bundle(
        provider.canonical_inputs,
        _graph_records_for(provider.canonical_inputs),
        bundle_dir,
        code_commit=SYNTHETIC_COMMIT,
        project_root=PROJECT_ROOT,
    )
    return load_bundle(bundle_dir)


def _flip_one_float64_bit(arr: np.ndarray) -> np.ndarray:
    copy = np.array(arr, dtype=np.float64, copy=True)
    bits = copy.view(np.uint64)
    bits[0] ^= np.uint64(1)
    return copy


def _sample_record_pair() -> list[tuple[str, dict[str, object], object, np.ndarray]]:
    head = HeadSpec(3, 12)
    neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=3, weight_decay=0.1, rgat_layers=1)
    cell_cpi = Cell(horizon=1, supervision="cpi_only")
    cell_all = Cell(horizon=1, supervision="forecast_all")

    ckpt_job = ("checkpoints", None, "cpu", cell_cpi, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (20,))
    ckpt_id = job_identity(ckpt_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
    ckpt_key = job_key(ckpt_id)
    ckpt_rec = (
        ResultRecord(
            cell=cell_cpi,
            config_id="V2A-D1-R003-W01-E020",
            seed=0,
            folds=(0,),
            predictions=np.array([0.1, 0.2, 0.3], dtype=np.float64),
            labels=np.array([0.15, 0.25, 0.35], dtype=np.float64),
            mask=np.array([True, True, False], dtype=np.bool_),
            complete=True,
        ),
    )
    ckpt_loss = np.linspace(1.25, 0.5, 20, dtype=np.float64)

    fit_job = ("fit", None, "cpu", cell_all, "V2B-D1-L03-H08-P00-F02-G30", 0, 0, head, neural, 0.2, 30)
    fit_id = job_identity(fit_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
    fit_key = job_key(fit_id)
    fit_rec = ResultRecord(
        cell=cell_all,
        config_id="V2B-D1-L03-H08-P00-F02-G30",
        seed=0,
        folds=(0,),
        predictions=np.array([0.4, 0.5, 0.6], dtype=np.float64),
        labels=np.array([0.45, 0.55, 0.65], dtype=np.float64),
        mask=np.array([True, True, True], dtype=np.bool_),
        complete=True,
    )
    fit_loss = np.linspace(2.0, 1.0, 20, dtype=np.float64)

    return [
        (ckpt_key, ckpt_id, ckpt_rec, ckpt_loss),
        (fit_key, fit_id, fit_rec, fit_loss),
    ]


class SentinelSubsetTests(unittest.TestCase):
    def test_sentinel_jobs_pins_exact_deterministic_subset(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        first = v2_launch.sentinel_jobs(provider, device="cpu")
        second = v2_launch.sentinel_jobs(provider, device="cpu")
        self.assertEqual(first, second)

        # Pinned 9-job dev subset (D-111 proof gate (2)):
        # 4 base configs x 2 seeds (0, 1) + 1 floor-cross fit (floor 15).
        self.assertEqual(len(first), 9)
        pinned_summary = [
            (
                job[0],
                job[3].horizon,
                job[3].supervision,
                job[4],
                job[5],
                job[6],
                job[8].rgat_layers,
                job[8].lags,
                job[8].width,
                job[8].learning_rate,
                job[8].weight_decay,
                job[8].shared_dropout,
                job[8].epochs,
                job[9],
                job[10],
                job[11] if job[0] == "checkpoints" else None,
            )
            for job in first
        ]
        self.assertEqual(
            pinned_summary,
            [
                ("checkpoints", 1, "cpi_only", "V2A-D1-R003-W01", 0, 0, 1, 3, 8, 0.003, 0.1, 0.0, 20, 0.0, 30, (20,)),
                ("checkpoints", 1, "cpi_only", "V2A-D1-R003-W01", 1, 0, 1, 3, 8, 0.003, 0.1, 0.0, 20, 0.0, 30, (20,)),
                ("fit", 1, "cpi_only", "V2B-D1-L06-H08-P01-F00-G30", 0, 0, 1, 6, 8, 0.003, 0.1, 0.1, 20, 0.0, 30, None),
                ("fit", 1, "cpi_only", "V2B-D1-L06-H08-P01-F00-G30", 1, 0, 1, 6, 8, 0.003, 0.1, 0.1, 20, 0.0, 30, None),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P00-F02-G30", 0, 0, 2, 6, 8, 0.003, 0.1, 0.0, 20, 0.2, 30, None),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P00-F02-G30", 1, 0, 2, 6, 8, 0.003, 0.1, 0.0, 20, 0.2, 30, None),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P01-F02-G30", 0, 0, 2, 6, 8, 0.003, 0.1, 0.1, 20, 0.2, 30, None),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P01-F02-G30", 1, 0, 2, 6, 8, 0.003, 0.1, 0.1, 20, 0.2, 30, None),
                ("fit", 1, "cpi_only", "V2B-D1-L06-H08-P00-F00-G15", 0, 0, 1, 6, 8, 0.003, 0.1, 0.0, 20, 0.0, 15, None),
            ],
        )

        # Verify every D-111 axis is covered and every job key is unique and approved.
        depths = {job[8].rgat_layers for job in first}
        cases = {job[3].supervision for job in first}
        dropouts = {job[8].shared_dropout for job in first}
        floors = {job[10] for job in first}
        self.assertEqual(depths, {1, 2})
        self.assertEqual(cases, {"cpi_only", "forecast_all"})
        self.assertEqual(dropouts, {0.0, 0.1})
        self.assertEqual(floors, {15, 30})
        self.assertEqual(sum(1 for job in first if job[10] != 30), 1)

        keys = set()
        for job in first:
            neural = job[8]
            self.assertIsInstance(neural, NeuralSpec)
            self.assertEqual(neural.network, "v2")
            self.assertIn(neural.learning_rate, V2_APPROVED_LEARNING_RATES)
            self.assertIn(neural.width, V2_APPROVED_WIDTHS)
            self.assertIn(neural.shared_dropout, V2_APPROVED_DROPOUTS)
            self.assertIn(neural.epochs, V2_APPROVED_EPOCHS)
            self.assertIn(neural.lags, V2_APPROVED_LAGS)
            self.assertIn(neural.weight_decay, V2_APPROVED_WEIGHT_DECAYS)
            self.assertIn(neural.rgat_layers, V2_APPROVED_RGAT_LAYERS)
            identity = job_identity(
                job,
                bundle_digest=BUNDLE_DIGEST,
                code_digest=CODE_DIGEST,
                device_class=DEVICE_CLASS,
            )
            keys.add(job_key(identity))
        self.assertEqual(len(keys), len(first))

    def test_run_v2_sentinel_writes_to_sentinel_records_and_matches_serial_vs_spawned(self) -> None:
        script = """
import json, os, sys, tempfile, torch
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
project_root = Path(sys.argv[2])
from abacus_core.tuning.bundle import load_bundle, write_bundle
from abacus_core.tuning.graph import GraphRecord
from abacus_core.tuning.job_records import compare_record_dirs, read_job_record
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.v2_launch import run_v2_sentinel

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
inputs = provider.canonical_inputs
nodes = tuple(inputs.node_ids)
graph_records = tuple(
    GraphRecord(
        floor=floor, fold_id=fold_id, horizon=horizon, reference="synthetic", row_count=12,
        node_set=nodes, candidates=edges, tested=edges, excluded=(), family_size=len(edges),
        p_raw={pair: 0.01 for pair in edges}, q_bh={pair: 0.05 for pair in edges},
        raw_survivors=edges, n_by=len(edges), n_bh_F=len(edges), fallback=False,
        fallback_edges=(), final_edges=edges, estimator="ols", lag_order=1,
        cpi_in_degree=sum(1 for _s, t in edges if t == nodes[0]), isolated_nodes=(),
    )
    for horizon, fold_id, floor in sorted(inputs.graphs)
    for edges in (tuple((nodes[s], nodes[t]) for s, t in inputs.graphs[(horizon, fold_id, floor)].edge_index.t().tolist()),)
)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    bundle_dir = root / "bundle"
    write_bundle(
        inputs,
        graph_records,
        bundle_dir,
        code_commit="0123456789abcdef0123456789abcdef01234567",
        project_root=project_root,
    )
    loaded = load_bundle(bundle_dir)
    run_a = root / "run-a"
    run_b = root / "run-b"
    dir_a = run_v2_sentinel(bundle=loaded, run_root=run_a, workers=1, device="cpu")
    dir_b = run_v2_sentinel(bundle=loaded, run_root=run_b, workers=2, device="cpu")
    report = compare_record_dirs(dir_a, dir_b)
    pids_a = sorted({read_job_record(p).worker_pid for p in dir_a.glob("*.pkl")})
    pids_b = sorted({read_job_record(p).worker_pid for p in dir_b.glob("*.pkl")})
    print(json.dumps({
        "parent_pid": os.getpid(),
        "pids_a": pids_a,
        "pids_b": pids_b,
        "dir_a": dir_a.name,
        "dir_b": dir_b.name,
        "ok": report.ok,
        "checked": report.checked,
        "heartbeat_a": (dir_a / "heartbeat.json").is_file(),
        "heartbeat_b": (dir_b / "heartbeat.json").is_file(),
    }))
"""
        done = subprocess.run(
            [sys.executable, "-c", script, json.dumps(sys.path), str(PROJECT_ROOT)],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["dir_a"], "sentinel-records")
        self.assertEqual(out["dir_b"], "sentinel-records")
        self.assertTrue(out["ok"])
        self.assertEqual(out["checked"], 9)
        self.assertTrue(out["heartbeat_a"])
        self.assertTrue(out["heartbeat_b"])
        # Serial ran in parent; workers=2 actually used a spawned pool of 2 child worker PIDs.
        self.assertEqual(out["pids_a"], [out["parent_pid"]])
        self.assertNotIn(out["parent_pid"], out["pids_b"])
        self.assertNotIn(None, out["pids_b"])
        self.assertEqual(len(out["pids_b"]), 2)

    def test_notebook_sentinel_switch_off_leaves_matrix_and_v2_cell_unchanged(self) -> None:
        notebook = json.loads((PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb").read_text(encoding="utf-8"))
        v2_source = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "t6a-v2-run")
        exe_source = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "t6a-exe-run")
        export_text = (PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.py").read_text(encoding="utf-8")

        # Export must include the switch (and regenerated parity).
        self.assertIn("ABACUS_6A_SENTINEL", v2_source)
        self.assertIn("run_v2_sentinel", v2_source)
        self.assertIn("ABACUS_6A_SENTINEL", exe_source)
        self.assertIn("ABACUS_6A_SENTINEL", export_text)
        self.assertIn("run_v2_sentinel", export_text)

        # Switch ON: v2 cell calls run_v2_sentinel ONLY, never run_v2_validation.
        sentinel_bundle = object()
        sentinel_root = Path("/tmp/fake-run-root")
        options = {"bundle": object(), "expected": object()}
        with mock.patch("abacus_core.tuning.v2_launch.run_v2_sentinel", return_value=sentinel_root / "sentinel-records") as sentinel, \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation") as validation, \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="registry") as registry:
            env_on = {k: v for k, v in os.environ.items() if not k.startswith("ABACUS_6A_")}
            env_on["ABACUS_6A_SENTINEL"] = "1"
            env_on["ABACUS_6A_NETWORK"] = "v2"
            with mock.patch.dict(os.environ, env_on, clear=True):
                exec(v2_source, {"t6p_loaded": sentinel_bundle, "T6A_ROOT": sentinel_root})
            sentinel.assert_called_once_with(
                bundle=sentinel_bundle,
                run_root=sentinel_root,
                validation_options=None,
            )
            validation.assert_not_called()
            registry.assert_not_called()

            # Switch OFF: v2 cell calls run_v2_validation exactly as before; sentinel not called.
            sentinel.reset_mock()
            env_off = {k: v for k, v in os.environ.items() if not k.startswith("ABACUS_6A_")}
            env_off["ABACUS_6A_NETWORK"] = "v2"
            with mock.patch.dict(os.environ, env_off, clear=True):
                exec(v2_source, {"v2_cell_settings": {}, "v2_validation_options": options})
            sentinel.assert_not_called()
            registry.assert_called_once_with({})
            validation.assert_called_once_with("registry", **options)

        # Switch ON in 6a.EXE-run skips the full matrix even if ABACUS_6A_FULL=1.
        self.assertIn('os.environ.get("ABACUS_6A_SENTINEL") != "1"', exe_source)

        # Verify exact byte-for-byte nbconvert export parity when nbconvert is installed in the image.
        try:
            import nbformat
            from nbconvert.exporters import PythonExporter
        except ImportError:
            pass
        else:
            nb_node = nbformat.read(PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb", as_version=4)
            body, _ = PythonExporter().from_notebook_node(nb_node)
            self.assertEqual(
                body.encode("utf-8"),
                (PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.py").read_bytes(),
            )

    def test_sentinel_jobs_scales_default_seeds_for_worker_gpu_count(self) -> None:
        base_env = {k: v for k, v in os.environ.items() if k != "ABACUS_WORKER_GPUS"}

        for folds_per_horizon in (2, 1):
            provider = SyntheticProvider(horizons=(1,), folds_per_horizon=folds_per_horizon)
            for gpu_spec in (None, "0", "0,1", "0,1,2,3", "0,1,2,3,4,5,6,7"):
                env = dict(base_env)
                if gpu_spec is not None:
                    env["ABACUS_WORKER_GPUS"] = gpu_spec
                with self.subTest(folds=folds_per_horizon, gpus=gpu_spec), mock.patch.dict(os.environ, env, clear=True):
                    jobs = v2_launch.sentinel_jobs(provider, device="cpu")
                    n_gpus = len(gpu_spec.split(",")) if gpu_spec is not None else 0
                    self.assertGreaterEqual(len(jobs), max(9, 2 * n_gpus))
                    # Keep full D-111 axis coverage and unique job keys.
                    self.assertEqual({job[8].rgat_layers for job in jobs}, {1, 2})
                    self.assertEqual({job[3].supervision for job in jobs}, {"cpi_only", "forecast_all"})
                    self.assertEqual({job[8].shared_dropout for job in jobs}, {0.0, 0.1})
                    self.assertEqual({job[10] for job in jobs}, {15, 30})
                    self.assertEqual({job[0] for job in jobs}, {"checkpoints", "fit"})
                    # Every job must use only legal VALIDATION_SEEDS and construct a real ResultRecord.
                    keys = set()
                    for job in jobs:
                        seed = job[5]
                        fold_id = job[6]
                        self.assertIn(seed, VALIDATION_SEEDS)
                        config_id = f"{job[4]}-E{job[11][0]:03d}" if job[0] == "checkpoints" else str(job[4])
                        rec = ResultRecord(
                            cell=job[3],
                            config_id=config_id,
                            seed=seed,
                            folds=(fold_id,),
                            predictions=np.array([0.1], dtype=np.float64),
                            labels=np.array([0.2], dtype=np.float64),
                            mask=np.array([True], dtype=np.bool_),
                            complete=True,
                        )
                        self.assertTrue(rec.complete)
                        keys.add(
                            job_key(
                                job_identity(
                                    job,
                                    bundle_digest=BUNDLE_DIGEST,
                                    code_digest=CODE_DIGEST,
                                    device_class=DEVICE_CLASS,
                                )
                            )
                        )
                    self.assertEqual(len(keys), len(jobs))

        # Explicit seed outside VALIDATION_SEEDS must be refused immediately.
        provider_2 = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        with self.assertRaises(ContractViolation):
            v2_launch.sentinel_jobs(provider_2, device="cpu", seeds=(0, 3))

    def test_run_v2_sentinel_refuses_nonempty_or_symlink_record_dir(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loaded = _write_synthetic_bundle(root / "bundle", provider)

            # Case 1: non-empty sentinel-records directory (e.g. previous no-MPS run).
            run_nonempty = root / "run-nonempty"
            existing = run_nonempty / "sentinel-records"
            existing.mkdir(parents=True)
            (existing / "stale.pkl").write_bytes(b"stale")
            with mock.patch.object(v2_launch, "_dispatch") as dispatch:
                with self.assertRaisesRegex(ContractViolation, "non-empty|fresh"):
                    v2_launch.run_v2_sentinel(bundle=loaded, run_root=run_nonempty, workers=1, device="cpu")
                dispatch.assert_not_called()

            # Case 2: symlink at sentinel-records.
            run_symlink = root / "run-symlink"
            run_symlink.mkdir(parents=True)
            target_dir = root / "target-dir"
            target_dir.mkdir()
            (run_symlink / "sentinel-records").symlink_to(target_dir)
            with mock.patch.object(v2_launch, "_dispatch") as dispatch:
                with self.assertRaises(ContractViolation):
                    v2_launch.run_v2_sentinel(bundle=loaded, run_root=run_symlink, workers=1, device="cpu")
                dispatch.assert_not_called()

    def test_run_v2_sentinel_refuses_stale_bundle_code_digest(self) -> None:
        from dataclasses import replace

        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loaded = _write_synthetic_bundle(root / "bundle", provider)
            stale = replace(loaded, manifest=replace(loaded.manifest, code_digest="0" * 64))
            with mock.patch.object(v2_launch, "_dispatch") as dispatch:
                with self.assertRaisesRegex(ContractViolation, "another source tree"):
                    v2_launch.run_v2_sentinel(bundle=stale, run_root=root / "run-stale", workers=1, device="cpu")
                dispatch.assert_not_called()

    def test_run_v2_sentinel_defaults_workers_to_max_four_or_worker_gpu_count(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loaded = _write_synthetic_bundle(root / "bundle", provider)
            base_env = {
                k: v for k, v in os.environ.items()
                if k not in ("ABACUS_WORKER_GPUS", "ABACUS_6A_WORKERS")
            }

            for idx, (gpu_spec, expected_workers) in enumerate((
                (None, 4),
                ("0", 4),
                ("0,1", 4),
                ("0,1,2,3", 8),
                ("0,1,2,3,4,5,6,7", 16),
            )):
                env = dict(base_env)
                if gpu_spec is not None:
                    env["ABACUS_WORKER_GPUS"] = gpu_spec
                with self.subTest(gpus=gpu_spec), \
                        mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(v2_launch, "_dispatch", return_value=[]) as dispatch:
                    v2_launch.run_v2_sentinel(bundle=loaded, run_root=root / f"run-{idx}", device="cpu")
                    self.assertEqual(dispatch.call_args.kwargs["workers"], expected_workers)

    def test_job_record_stores_gpu_index_and_uuid_outside_key_and_identity(self) -> None:
        entries = _sample_record_pair()
        key, identity, result, loss = entries[1]
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            path_a = write_job_record(
                dir_a, key, identity, result, loss, mps=False, gpu_index=0, gpu_uuid="uuid-gpu-0",
            )
            path_b = write_job_record(
                dir_b, key, identity, result, loss, mps=True, gpu_index=5, gpu_uuid="uuid-gpu-5",
            )
            rec_a = job_records.read_job_record(path_a, expected_key=key, expected_identity=identity)
            rec_b = job_records.read_job_record(path_b, expected_key=key, expected_identity=identity)

            # Metadata round-trips accurately and never leaks into key or identity.
            self.assertEqual(rec_a.key, rec_b.key)
            self.assertEqual(rec_a.identity, rec_b.identity)
            self.assertNotIn("gpu_index", rec_a.identity)
            self.assertNotIn("gpu_uuid", rec_a.identity)
            self.assertEqual(rec_a.gpu_index, 0)
            self.assertEqual(rec_a.gpu_uuid, "uuid-gpu-0")
            self.assertEqual(rec_b.gpu_index, 5)
            self.assertEqual(rec_b.gpu_uuid, "uuid-gpu-5")

            # Dispatch passes worker GPU metadata into JobRecordStore.save.
            store_dir = dir_a / "dispatched"
            store = job_records.JobRecordStore(
                store_dir, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )
            head = HeadSpec(3, 12)
            neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=3, weight_decay=0.1, rgat_layers=1)
            fit_job = (
                "fit", None, "cpu", Cell(horizon=1, supervision="forecast_all"),
                "V2B-D1-L03-H08-P00-F02-G30", 0, 0, head, neural, 0.2, 30,
            )
            with mock.patch.object(v2_launch, "_run_v2_job_with_losses", return_value=(result, loss)), \
                    mock.patch("abacus_core.model.walkforward._worker_gpu_metadata", return_value=(3, "uuid-gpu-3")):
                v2_launch._dispatch([fit_job], workers=1, record_store=store)
            saved_key = job_key(store.identity_for(fit_job))
            saved = job_records.read_job_record(store.record_path(saved_key), expected_key=saved_key)
            self.assertEqual(saved.gpu_index, 3)
            self.assertEqual(saved.gpu_uuid, "uuid-gpu-3")

    def test_worker_gpu_metadata_uses_torch_properties_and_nvidia_smi_fallback(self) -> None:
        from abacus_core.model import walkforward

        self.assertEqual(walkforward._worker_gpu_metadata("cpu"), (None, None))

        # Primary path: torch.cuda.get_device_properties(0).uuid after pinning.
        with mock.patch.object(walkforward, "_worker_gpu_id", "2"), \
                mock.patch.object(walkforward, "_worker_gpu_uuid", None), \
                mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(uuid="aaa-bbb-2")):
            self.assertEqual(walkforward._worker_gpu_metadata("cuda"), (2, "GPU-aaa-bbb-2"))

        # Fallback path: nvidia-smi -i <gpu_index> when torch properties are unavailable.
        fake_smi = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="GPU-ccc-ddd-5\n", stderr="",
        )
        with mock.patch.object(walkforward, "_worker_gpu_id", "5"), \
                mock.patch.object(walkforward, "_worker_gpu_uuid", None), \
                mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch("abacus_core.model.walkforward.subprocess.run", return_value=fake_smi) as smi_run:
            self.assertEqual(walkforward._worker_gpu_metadata("cuda"), (5, "GPU-ccc-ddd-5"))
            self.assertIn("-i", smi_run.call_args.args[0])
            self.assertIn("5", smi_run.call_args.args[0])

        # RuntimeError from torch.cuda.get_device_properties falls back to nvidia-smi.
        with mock.patch.object(walkforward, "_worker_gpu_id", "5"), \
                mock.patch.object(walkforward, "_worker_gpu_uuid", None), \
                mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.get_device_properties", side_effect=RuntimeError("cuda query failed")), \
                mock.patch("abacus_core.model.walkforward.subprocess.run", return_value=fake_smi) as smi_run:
            self.assertEqual(walkforward._worker_gpu_metadata("cuda"), (5, "GPU-ccc-ddd-5"))
            smi_run.assert_called_once()

        # Unrelated errors must propagate rather than silently falling back.
        with mock.patch.object(walkforward, "_worker_gpu_id", "5"), \
                mock.patch.object(walkforward, "_worker_gpu_uuid", None), \
                mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.get_device_properties", side_effect=KeyError("unexpected")), \
                mock.patch("abacus_core.model.walkforward.subprocess.run", return_value=fake_smi) as smi_run:
            with self.assertRaises(KeyError):
                walkforward._worker_gpu_metadata("cuda")
            smi_run.assert_not_called()

    def test_worker_mps_metadata_records_pipe_and_live_control_socket(self) -> None:
        from abacus_core.model import walkforward

        clean_env = {k: v for k, v in os.environ.items() if k != "CUDA_MPS_PIPE_DIRECTORY"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(walkforward._worker_mps_metadata(), (None, False))

        with tempfile.TemporaryDirectory() as tmp:
            pipe_dir = Path(tmp) / "nvidia-mps-0"
            pipe_dir.mkdir()
            with mock.patch.dict(os.environ, {**clean_env, "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir)}, clear=True):
                self.assertEqual(walkforward._worker_mps_metadata(), (str(pipe_dir), False))
                # A directory named 'control' does not count as a control socket/pipe.
                (pipe_dir / "control").mkdir()
                self.assertEqual(walkforward._worker_mps_metadata(), (str(pipe_dir), False))
                (pipe_dir / "control").rmdir()
                # A real control pipe/socket file makes it live.
                os.mkfifo(pipe_dir / "control")
                self.assertEqual(walkforward._worker_mps_metadata(), (str(pipe_dir), True))

        # Spawned workers persist mps_pipe and mps_pipe_live into durable job records.
        script = """
import json, os, sys, tempfile, torch
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.job_records import JobRecordStore, device_class_string, read_job_record
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.v2_launch import _dispatch

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
jobs = [
    ("fit", provider, "cpu", cell, "V2B-D1-L06-H08-P00-F00-G30", 0, 0, head, neural, 0.0, 30),
    ("fit", provider, "cpu", cell, "V2B-D1-L06-H08-P00-F00-G30", 1, 0, head, neural, 0.0, 30),
]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for idx in (0, 1):
        p = root / f"mps-{idx}"
        p.mkdir()
        os.mkfifo(p / "control")
    os.environ["ABACUS_WORKER_GPUS"] = "0,1"
    os.environ["ABACUS_MPS_PIPE_PREFIX"] = str(root / "mps-")
    os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    store = JobRecordStore(root / "rec", bundle_digest="a" * 64, code_digest="b" * 64, device_class=device_class_string("cpu"))
    _dispatch(jobs, workers=2, record_store=store)
    recs = [read_job_record(p) for p in sorted((root / "rec").glob("*.pkl"))]
    print(json.dumps([(r.mps, r.mps_pipe, r.mps_pipe_live) for r in recs]))
"""
        done = subprocess.run(
            [sys.executable, "-c", script, json.dumps(sys.path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        rows = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(len(rows), 2)
        for mps_flag, pipe, live in rows:
            self.assertTrue(mps_flag)
            self.assertIsInstance(pipe, str)
            self.assertTrue(pipe.endswith(("mps-0", "mps-1")))
            self.assertTrue(live)


class JobRecordCompareTests(unittest.TestCase):
    def _write_fixture_dirs(self, dir_a: Path, dir_b: Path) -> list[tuple[str, dict[str, object], object, np.ndarray]]:
        entries = _sample_record_pair()
        for key, identity, result, loss in entries:
            write_job_record(dir_a, key, identity, result, loss)
            write_job_record(dir_b, key, identity, result, loss)
        return entries

    def _run_cli(self, dir_a: Path, dir_b: Path, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "abacus_core.tuning.job_records", "compare", str(dir_a), str(dir_b), *extra],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_compare_passes_on_identical_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            self._write_fixture_dirs(dir_a, dir_b)

            report = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertTrue(report.ok)
            self.assertEqual(report.checked, 2)
            self.assertEqual(report.only_in_a, ())
            self.assertEqual(report.only_in_b, ())
            self.assertEqual(report.mismatches, ())

            cli = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn("OK: 2", cli.stdout)

    def test_compare_fails_on_one_flipped_byte(self) -> None:
        for mode in ("prediction_bit", "train_loss_bit", "label_bit", "mask_bit", "raw_file_byte"):
            with self.subTest(mode=mode), \
                    tempfile.TemporaryDirectory() as tmp_a, \
                    tempfile.TemporaryDirectory() as tmp_b:
                dir_a, dir_b = Path(tmp_a), Path(tmp_b)
                entries = _sample_record_pair()
                for key, identity, result, loss in entries:
                    write_job_record(dir_a, key, identity, result, loss)

                # Write first entry unchanged, mutate second ("fit") entry according to mode.
                write_job_record(dir_b, *entries[0])
                fit_key, fit_id, fit_rec_obj, fit_loss = entries[1]
                assert isinstance(fit_rec_obj, ResultRecord)

                if mode == "prediction_bit":
                    mutated_rec = ResultRecord(
                        cell=fit_rec_obj.cell,
                        config_id=fit_rec_obj.config_id,
                        seed=fit_rec_obj.seed,
                        folds=fit_rec_obj.folds,
                        predictions=_flip_one_float64_bit(fit_rec_obj.predictions),
                        labels=fit_rec_obj.labels.copy(),
                        mask=fit_rec_obj.mask.copy(),
                        complete=fit_rec_obj.complete,
                    )
                    write_job_record(dir_b, fit_key, fit_id, mutated_rec, fit_loss)
                elif mode == "train_loss_bit":
                    write_job_record(dir_b, fit_key, fit_id, fit_rec_obj, _flip_one_float64_bit(fit_loss))
                elif mode == "label_bit":
                    mutated_rec = ResultRecord(
                        cell=fit_rec_obj.cell,
                        config_id=fit_rec_obj.config_id,
                        seed=fit_rec_obj.seed,
                        folds=fit_rec_obj.folds,
                        predictions=fit_rec_obj.predictions.copy(),
                        labels=_flip_one_float64_bit(fit_rec_obj.labels),
                        mask=fit_rec_obj.mask.copy(),
                        complete=fit_rec_obj.complete,
                    )
                    write_job_record(dir_b, fit_key, fit_id, mutated_rec, fit_loss)
                elif mode == "mask_bit":
                    mutated_mask = fit_rec_obj.mask.copy()
                    mutated_mask[0] = not mutated_mask[0]
                    mutated_rec = ResultRecord(
                        cell=fit_rec_obj.cell,
                        config_id=fit_rec_obj.config_id,
                        seed=fit_rec_obj.seed,
                        folds=fit_rec_obj.folds,
                        predictions=fit_rec_obj.predictions.copy(),
                        labels=fit_rec_obj.labels.copy(),
                        mask=mutated_mask,
                        complete=fit_rec_obj.complete,
                    )
                    write_job_record(dir_b, fit_key, fit_id, mutated_rec, fit_loss)
                else:
                    path_b = write_job_record(dir_b, fit_key, fit_id, fit_rec_obj, fit_loss)
                    raw = bytearray(path_b.read_bytes())
                    raw[-1] ^= 0x01
                    path_b.write_bytes(bytes(raw))

                report = job_records.compare_record_dirs(dir_a, dir_b)
                self.assertFalse(report.ok)
                self.assertEqual(len(report.mismatches), 1)
                self.assertEqual(report.mismatches[0][0], fit_key)

                cli = self._run_cli(dir_a, dir_b)
                self.assertEqual(cli.returncode, 1)
                self.assertIn(fit_key, cli.stderr + cli.stdout)

    def test_compare_fails_on_missing_or_extra_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            entries = self._write_fixture_dirs(dir_a, dir_b)
            missing_key = entries[1][0]
            (dir_b / f"{missing_key}.pkl").unlink()

            report = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertFalse(report.ok)
            self.assertEqual(report.only_in_a, (missing_key,))
            self.assertEqual(report.only_in_b, ())

            cli = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli.returncode, 1)
            self.assertIn(missing_key, cli.stderr + cli.stdout)

            # Reverse direction: extra key in B (missing in A).
            rev = job_records.compare_record_dirs(dir_b, dir_a)
            self.assertFalse(rev.ok)
            self.assertEqual(rev.only_in_a, ())
            self.assertEqual(rev.only_in_b, (missing_key,))

    def test_compare_ignores_mps_metadata_and_timestamp_differences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            entries = _sample_record_pair()
            for idx, (key, identity, result, loss) in enumerate(entries):
                path_a = write_job_record(
                    dir_a, key, identity, result, loss,
                    mps=False, gpu_index=0, gpu_uuid=f"uuid-a-{idx}", worker_pid=1001 + idx,
                )
                path_b = write_job_record(
                    dir_b, key, identity, result, loss,
                    mps=True, gpu_index=1, gpu_uuid=f"uuid-b-{idx}", worker_pid=2001 + idx,
                )
                # Raw on-disk pickle bytes and outer payload_sha256 genuinely differ due to metadata.
                self.assertNotEqual(path_a.read_bytes(), path_b.read_bytes())
                rec_a = job_records.read_job_record(path_a, expected_key=key)
                rec_b = job_records.read_job_record(path_b, expected_key=key)
                self.assertNotEqual(rec_a.payload_sha256, rec_b.payload_sha256)
                self.assertFalse(rec_a.mps)
                self.assertTrue(rec_b.mps)
                self.assertNotEqual(rec_a.gpu_uuid, rec_b.gpu_uuid)
                self.assertNotEqual(rec_a.worker_pid, rec_b.worker_pid)

            (dir_a / "heartbeat.json").write_text(
                json.dumps({"utc_time": "2026-12-07T01:00:00Z", "pid": 100, "mps": False}) + "\n",
                encoding="utf-8",
            )
            (dir_b / "heartbeat.json").write_text(
                json.dumps({"utc_time": "2026-12-07T02:30:00Z", "pid": 200, "mps": True}) + "\n",
                encoding="utf-8",
            )

            report = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertTrue(report.ok)
            self.assertEqual(report.checked, 2)
            self.assertEqual(report.mps_a, (False,))
            self.assertEqual(report.mps_b, (True,))

            cli = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn("OK: 2", cli.stdout)

    def test_compare_rejects_missing_dir_empty_dirs_and_corrupt_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_a = root / "valid-a"
            valid_b = root / "valid-b"
            entries = self._write_fixture_dirs(valid_a, valid_b)

            # Missing directory (side A and side B).
            missing = root / "does-not-exist"
            for left, right in ((missing, valid_b), (valid_a, missing)):
                with self.subTest(case="missing", left=left.name, right=right.name):
                    rep = job_records.compare_record_dirs(left, right)
                    self.assertFalse(rep.ok)
                    self.assertTrue(any(k == "<dir>" for k, _ in rep.mismatches))
                    cli = self._run_cli(left, right)
                    self.assertEqual(cli.returncode, 1)

            # Two empty directories.
            empty_a = root / "empty-a"
            empty_b = root / "empty-b"
            empty_a.mkdir()
            empty_b.mkdir()
            rep_empty = job_records.compare_record_dirs(empty_a, empty_b)
            self.assertFalse(rep_empty.ok)
            self.assertTrue(any(k == "<empty>" for k, _ in rep_empty.mismatches))
            cli_empty = self._run_cli(empty_a, empty_b)
            self.assertEqual(cli_empty.returncode, 1)

            # Corrupt/truncated record in side A and in side B.
            target_key = entries[0][0]
            orig_bytes = (valid_a / f"{target_key}.pkl").read_bytes()
            for side, target_dir in (("dir_a", valid_a), ("dir_b", valid_b)):
                with self.subTest(case="corrupt", side=side):
                    (target_dir / f"{target_key}.pkl").write_bytes(b"\x80\x05corrupt-truncated")
                    try:
                        rep_corrupt = job_records.compare_record_dirs(valid_a, valid_b)
                        self.assertFalse(rep_corrupt.ok)
                        self.assertEqual(len(rep_corrupt.mismatches), 1)
                        self.assertEqual(rep_corrupt.mismatches[0][0], target_key)
                        self.assertIn(f"{side} invalid", rep_corrupt.mismatches[0][1])
                        cli_corrupt = self._run_cli(valid_a, valid_b)
                        self.assertEqual(cli_corrupt.returncode, 1)
                        self.assertIn(target_key, cli_corrupt.stderr)
                    finally:
                        (target_dir / f"{target_key}.pkl").write_bytes(orig_bytes)

    def test_compare_refuses_same_resolved_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "records"
            entries = _sample_record_pair()
            for key, identity, result, loss in entries:
                write_job_record(dir_a, key, identity, result, loss)
            alias = root / "records-symlink"
            alias.symlink_to(dir_a)

            for other in (dir_a, alias):
                with self.subTest(other=other.name):
                    report = job_records.compare_record_dirs(dir_a, other)
                    self.assertFalse(report.ok)
                    self.assertTrue(any(k == "<dir>" for k, _ in report.mismatches))
                    cli = self._run_cli(dir_a, other)
                    self.assertEqual(cli.returncode, 1)
                    self.assertIn("same directory", cli.stderr.lower())

    def test_compare_reports_mps_and_gpu_uuids_and_enforces_proof_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            entries = _sample_record_pair()
            uuids_a = ("uuid-a-0", "uuid-a-1")
            uuids_b = ("uuid-b-0", "uuid-b-1")
            for idx, (key, identity, result, loss) in enumerate(entries):
                write_job_record(dir_a, key, identity, result, loss, mps=False, gpu_index=idx, gpu_uuid=uuids_a[idx])
                write_job_record(
                    dir_b, key, identity, result, loss,
                    mps=True, gpu_index=idx, gpu_uuid=uuids_b[idx],
                    mps_pipe=f"/tmp/nvidia-mps-{idx}", mps_pipe_live=True,
                )

            # Valid proof: A all mps=False, B all mps=True with live MPS pipes, B covers 2 distinct GPU UUIDs.
            report = job_records.compare_record_dirs(dir_a, dir_b, require_mps_differ=True, require_gpus=2)
            self.assertTrue(report.ok)
            self.assertEqual(report.mps_a, (False,))
            self.assertEqual(report.mps_b, (True,))
            self.assertEqual(report.gpu_uuids_a, uuids_a)
            self.assertEqual(report.gpu_uuids_b, uuids_b)

            cli = self._run_cli(dir_a, dir_b, "--require-mps-differ", "--require-gpus", "2")
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn("OK: 2", cli.stdout)
            self.assertIn("uuid-a-0", cli.stdout)
            self.assertIn("uuid-b-1", cli.stdout)
            self.assertIn("false", cli.stdout.lower())
            self.assertIn("true", cli.stdout.lower())

            # --require-gpus fails when side B covers fewer than N distinct GPU UUIDs.
            too_many = job_records.compare_record_dirs(dir_a, dir_b, require_gpus=3)
            self.assertFalse(too_many.ok)
            self.assertTrue(any(k == "<gpus>" for k, _ in too_many.mismatches))
            cli_gpus_fail = self._run_cli(dir_a, dir_b, "--require-gpus", "3")
            self.assertEqual(cli_gpus_fail.returncode, 1)
            self.assertIn("uuid-b-0", cli_gpus_fail.stderr)

            # Reversed sides (A=True, B=False) fail --require-mps-differ.
            reversed_mps = job_records.compare_record_dirs(dir_b, dir_a, require_mps_differ=True)
            self.assertFalse(reversed_mps.ok)
            self.assertTrue(any(k == "<mps>" for k, _ in reversed_mps.mismatches))
            cli_rev_fail = self._run_cli(dir_b, dir_a, "--require-mps-differ")
            self.assertEqual(cli_rev_fail.returncode, 1)

        # Side B with mps=True but missing/dead worker MPS pipe fails --require-mps-differ (D-ii).
        for case, pipe_val, live_val in (
            ("no_pipe", None, False),
            ("dead_pipe", "/tmp/nvidia-mps-0", False),
        ):
            with self.subTest(mps_b_case=case), \
                    tempfile.TemporaryDirectory() as tmp_a, \
                    tempfile.TemporaryDirectory() as tmp_b:
                dir_a, dir_b = Path(tmp_a), Path(tmp_b)
                for key, identity, result, loss in _sample_record_pair():
                    write_job_record(dir_a, key, identity, result, loss, mps=False)
                    write_job_record(
                        dir_b, key, identity, result, loss,
                        mps=True, mps_pipe=pipe_val, mps_pipe_live=live_val,
                    )
                rep = job_records.compare_record_dirs(dir_a, dir_b, require_mps_differ=True)
                self.assertFalse(rep.ok)
                self.assertTrue(any(k == "<mps>" for k, _ in rep.mismatches))
                cli_dead = self._run_cli(dir_a, dir_b, "--require-mps-differ")
                self.assertEqual(cli_dead.returncode, 1)

        # Both sides mps=False fail --require-mps-differ; missing GPU UUIDs fail --require-gpus 1.
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            for key, identity, result, loss in _sample_record_pair():
                write_job_record(dir_a, key, identity, result, loss, mps=False)
                write_job_record(dir_b, key, identity, result, loss, mps=False)

            both_false = job_records.compare_record_dirs(dir_a, dir_b, require_mps_differ=True)
            self.assertFalse(both_false.ok)
            self.assertTrue(any(k == "<mps>" for k, _ in both_false.mismatches))

            no_gpu_uuids = job_records.compare_record_dirs(dir_a, dir_b, require_gpus=1)
            self.assertFalse(no_gpu_uuids.ok)
            self.assertTrue(any(k == "<gpus>" for k, _ in no_gpu_uuids.mismatches))

            cli_both_false = self._run_cli(dir_a, dir_b, "--require-mps-differ", "--require-gpus", "1")
            self.assertEqual(cli_both_false.returncode, 1)

    def test_compare_enforces_expected_manifest_and_record_completeness(self) -> None:
        # 1. Dropping the SAME job on BOTH sides fails when sentinel-manifest.json or --expect-jobs is used.
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            entries = self._write_fixture_dirs(dir_a, dir_b)
            expected_keys = [e[0] for e in entries]
            manifest_payload = json.dumps({"schema": "abacus-sentinel-manifest-v1", "expected_keys": expected_keys}) + "\n"
            (dir_a / job_records.SENTINEL_MANIFEST_FILENAME).write_text(manifest_payload, encoding="utf-8")
            (dir_b / job_records.SENTINEL_MANIFEST_FILENAME).write_text(manifest_payload, encoding="utf-8")

            # Complete pair passes with manifest auto-detected and with explicit --expect-jobs.
            self.assertTrue(job_records.compare_record_dirs(dir_a, dir_b).ok)
            cli_ok = self._run_cli(
                dir_a, dir_b, "--expect-jobs", str(dir_a / job_records.SENTINEL_MANIFEST_FILENAME),
            )
            self.assertEqual(cli_ok.returncode, 0, cli_ok.stderr)

            # Drop the same job on BOTH sides -> both auto-manifest and --expect-jobs must fail.
            dropped_key = entries[1][0]
            (dir_a / f"{dropped_key}.pkl").unlink()
            (dir_b / f"{dropped_key}.pkl").unlink()

            rep_auto = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertFalse(rep_auto.ok)
            self.assertTrue(any(k == "<expect>" and dropped_key in reason for k, reason in rep_auto.mismatches))
            cli_auto = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli_auto.returncode, 1)

            manifest_copy = dir_a.parent / "expected.json"
            manifest_copy.write_text(manifest_payload, encoding="utf-8")
            (dir_a / job_records.SENTINEL_MANIFEST_FILENAME).unlink()
            (dir_b / job_records.SENTINEL_MANIFEST_FILENAME).unlink()
            rep_explicit = job_records.compare_record_dirs(dir_a, dir_b, expect_jobs=manifest_copy)
            self.assertFalse(rep_explicit.ok)
            self.assertTrue(any(k == "<expect>" and dropped_key in reason for k, reason in rep_explicit.mismatches))
            cli_explicit = self._run_cli(dir_a, dir_b, "--expect-jobs", str(manifest_copy))
            self.assertEqual(cli_explicit.returncode, 1)

        # 2. Incomplete record (complete=False or truncated train_loss) fails even if both sides match identically.
        for bad_mode in ("complete_false", "truncated_loss"):
            with self.subTest(bad_mode=bad_mode), \
                    tempfile.TemporaryDirectory() as tmp_a, \
                    tempfile.TemporaryDirectory() as tmp_b:
                dir_a, dir_b = Path(tmp_a), Path(tmp_b)
                key, identity, rec_obj, loss = _sample_record_pair()[1]
                assert isinstance(rec_obj, ResultRecord)
                if bad_mode == "complete_false":
                    bad_rec = ResultRecord(
                        cell=rec_obj.cell,
                        config_id=rec_obj.config_id,
                        seed=rec_obj.seed,
                        folds=rec_obj.folds,
                        predictions=rec_obj.predictions.copy(),
                        labels=rec_obj.labels.copy(),
                        mask=rec_obj.mask.copy(),
                        complete=False,
                    )
                    bad_loss = loss
                else:
                    bad_rec = rec_obj
                    bad_loss = loss[:3]
                write_job_record(dir_a, key, identity, bad_rec, bad_loss)
                write_job_record(dir_b, key, identity, bad_rec, bad_loss)
                rep = job_records.compare_record_dirs(dir_a, dir_b)
                self.assertFalse(rep.ok)
                self.assertTrue(any(k == key for k, _ in rep.mismatches))
                cli_bad = self._run_cli(dir_a, dir_b)
                self.assertEqual(cli_bad.returncode, 1)

        # 3. run_v2_sentinel writes sentinel-manifest.json listing all expected keys.
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loaded = _write_synthetic_bundle(root / "bundle", provider)
            with mock.patch.object(v2_launch, "_dispatch", return_value=[]):
                rec_dir = v2_launch.run_v2_sentinel(bundle=loaded, run_root=root / "run", workers=1, device="cpu")
            manifest_path = rec_dir / job_records.SENTINEL_MANIFEST_FILENAME
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["expected_keys"]), 9)
            self.assertEqual(len(set(manifest["expected_keys"])), 9)

    def test_compare_tolerance_from_passes_within_control_bound_and_reports_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrl_a = root / "no-mps-1"
            ctrl_b = root / "no-mps-2"
            mps_dir = root / "mps"
            entries = _sample_record_pair()
            pred_bound = 5.0e-7
            loss_bound = 1.2e-7

            for idx, (key, identity, rec_obj, loss) in enumerate(entries):
                write_job_record(
                    ctrl_a, key, identity, rec_obj, loss,
                    mps=False, gpu_index=idx, gpu_uuid=f"uuid-{idx}",
                )
                if isinstance(rec_obj, ResultRecord):
                    ctrl_rec: object = ResultRecord(
                        cell=rec_obj.cell,
                        config_id=rec_obj.config_id,
                        seed=rec_obj.seed,
                        folds=rec_obj.folds,
                        predictions=rec_obj.predictions + np.array([pred_bound, 0.0, 0.0], dtype=np.float64),
                        labels=rec_obj.labels.copy(),
                        mask=rec_obj.mask.copy(),
                        complete=rec_obj.complete,
                    )
                    mps_rec: object = ResultRecord(
                        cell=rec_obj.cell,
                        config_id=rec_obj.config_id,
                        seed=rec_obj.seed,
                        folds=rec_obj.folds,
                        predictions=rec_obj.predictions + np.array([4.0e-7, 0.0, 0.0], dtype=np.float64),
                        labels=rec_obj.labels.copy(),
                        mask=rec_obj.mask.copy(),
                        complete=rec_obj.complete,
                    )
                else:
                    ctrl_rec = rec_obj
                    mps_rec = rec_obj
                ctrl_loss = loss.copy()
                ctrl_loss[0] += loss_bound if idx == 1 else 0.0
                mps_loss = loss.copy()
                mps_loss[0] += 1.0e-7 if idx == 1 else 0.0
                write_job_record(
                    ctrl_b, key, identity, ctrl_rec, ctrl_loss,
                    mps=False, gpu_index=idx, gpu_uuid=f"uuid-{idx}",
                )
                write_job_record(
                    mps_dir, key, identity, mps_rec, mps_loss,
                    mps=True, gpu_index=idx, gpu_uuid=f"uuid-{idx}",
                    mps_pipe=f"/tmp/nvidia-mps-{idx}", mps_pipe_live=True,
                )

            manifest = root / "expected.json"
            manifest.write_text(
                json.dumps({"schema": "abacus-sentinel-manifest-v1", "expected_keys": [e[0] for e in entries]}) + "\n",
                encoding="utf-8",
            )

            # Default byte-identical mode still fails on the float diff.
            self.assertFalse(job_records.compare_record_dirs(ctrl_a, mps_dir).ok)

            # Tolerance mode passes when reusing ctrl_a as DIR_A (the 3-run shakedown layout) with all gates active.
            report = job_records.compare_record_dirs(
                ctrl_a,
                mps_dir,
                tolerance_from=(ctrl_a, ctrl_b),
                require_mps_differ=True,
                require_gpus=2,
                expect_jobs=manifest,
            )
            self.assertTrue(report.ok, report.mismatches)
            self.assertTrue(report.tolerance_mode)
            by_field = {row.field_path: row for row in report.field_tolerances}
            self.assertIn("result.predictions", by_field)
            self.assertIn("train_loss", by_field)
            self.assertAlmostEqual(by_field["result.predictions"].control_bound, pred_bound, places=15)
            self.assertAlmostEqual(by_field["result.predictions"].measured_diff, 4.0e-7, places=15)
            self.assertEqual(by_field["result.predictions"].measured_key, entries[1][0])
            self.assertAlmostEqual(by_field["train_loss"].control_bound, loss_bound, places=15)
            self.assertAlmostEqual(by_field["train_loss"].measured_diff, 1.0e-7, places=15)
            self.assertEqual(by_field["train_loss"].measured_key, entries[1][0])

            cli = self._run_cli(
                ctrl_a, mps_dir,
                "--tolerance-from", str(ctrl_a), str(ctrl_b),
                "--require-mps-differ", "--require-gpus", "2",
                "--expect-jobs", str(manifest),
            )
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertNotIn("bit-for-bit", cli.stdout)
            self.assertIn("result.predictions", cli.stdout)
            self.assertIn("train_loss", cli.stdout)
            self.assertIn(entries[1][0], cli.stdout)

    def test_compare_tolerance_from_fails_when_exceeding_bound_by_one_float32_ulp(self) -> None:
        for field_name in ("predictions", "train_loss"):
            with self.subTest(field=field_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ctrl_a, ctrl_b, dir_b = root / "ctrl-a", root / "ctrl-b", root / "dir-b"
                entries = _sample_record_pair()
                bound = 5.0e-7
                over_bound = bound + float(np.spacing(np.float32(bound)))
                self.assertGreater(over_bound, bound)

                for key, identity, rec_obj, loss in entries:
                    write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False)
                    if isinstance(rec_obj, ResultRecord):
                        ctrl_preds = rec_obj.predictions.copy()
                        b_preds = rec_obj.predictions.copy()
                        ctrl_loss = loss.copy()
                        b_loss = loss.copy()
                        if field_name == "predictions":
                            ctrl_preds[0] += bound
                            b_preds[0] += over_bound
                        else:
                            ctrl_loss[0] += bound
                            b_loss[0] += over_bound
                        ctrl_rec: object = ResultRecord(
                            cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                            folds=rec_obj.folds, predictions=ctrl_preds,
                            labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=rec_obj.complete,
                        )
                        b_rec: object = ResultRecord(
                            cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                            folds=rec_obj.folds, predictions=b_preds,
                            labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=rec_obj.complete,
                        )
                    else:
                        ctrl_rec, b_rec = rec_obj, rec_obj
                        ctrl_loss, b_loss = loss, loss
                    write_job_record(ctrl_b, key, identity, ctrl_rec, ctrl_loss, mps=False)
                    write_job_record(dir_b, key, identity, b_rec, b_loss, mps=False)

                report = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=(ctrl_a, ctrl_b))
                self.assertFalse(report.ok)
                self.assertTrue(any(k == entries[1][0] for k, _ in report.mismatches))
                cli = self._run_cli(ctrl_a, dir_b, "--tolerance-from", str(ctrl_a), str(ctrl_b))
                self.assertEqual(cli.returncode, 1)
                self.assertIn(entries[1][0], cli.stderr)
                self.assertIn("control_bound", cli.stderr)

    def test_compare_tolerance_from_keeps_labels_masks_ints_and_nan_positions_exact(self) -> None:
        # Matching NaN positions pass while finite entries stay within bound; any label/mask/int/NaN/dtype mismatch fails.
        for mode in ("matching_nan", "nan_mismatch", "label_tiny_diff", "mask_flip", "int_field_diff", "dtype_mismatch"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ctrl_a, ctrl_b, dir_b = root / "ctrl-a", root / "ctrl-b", root / "dir-b"
                key, identity, rec_obj, loss = _sample_record_pair()[1]
                assert isinstance(rec_obj, ResultRecord)

                base_preds = rec_obj.predictions.copy()
                if mode in ("matching_nan", "nan_mismatch"):
                    base_preds[0] = np.nan
                base_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=base_preds,
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                ctrl_preds = base_preds.copy()
                ctrl_preds[1] += 1.0e-2
                ctrl_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=ctrl_preds,
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )

                b_preds = base_preds.copy()
                b_preds[1] += 5.0e-3
                b_labels = rec_obj.labels.copy()
                b_mask = rec_obj.mask.copy()
                b_seed = rec_obj.seed
                if mode == "nan_mismatch":
                    b_preds[0] = 0.4
                elif mode == "label_tiny_diff":
                    b_labels[0] += 1.0e-12
                elif mode == "mask_flip":
                    b_mask[0] = not b_mask[0]
                elif mode == "int_field_diff":
                    b_seed = 1
                elif mode == "dtype_mismatch":
                    b_preds = b_preds.astype(np.float32)  # type: ignore[assignment]
                b_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=b_seed,
                    folds=rec_obj.folds, predictions=b_preds,
                    labels=b_labels, mask=b_mask, complete=True,
                )

                write_job_record(ctrl_a, key, identity, base_rec, loss, mps=False)
                write_job_record(ctrl_b, key, identity, ctrl_rec, loss + 1.0e-2, mps=False)
                write_job_record(dir_b, key, identity, b_rec, loss + 5.0e-3, mps=False)

                report = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=(ctrl_a, ctrl_b))
                self.assertNotIn("result.labels", {ft.field_path for ft in report.field_tolerances})
                if mode == "matching_nan":
                    self.assertTrue(report.ok, report.mismatches)
                else:
                    self.assertFalse(report.ok)
                    self.assertTrue(any(k == key for k, _ in report.mismatches))
                    if mode == "label_tiny_diff":
                        self.assertTrue(any("exact array bytes differ" in msg for _, msg in report.mismatches))

        # Even if the control pair itself differed in labels, labels are never tolerance-bounded.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrl_a, ctrl_b, dir_b = root / "ctrl-a", root / "ctrl-b", root / "dir-b"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)
            ctrl_b_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions.copy(),
                labels=rec_obj.labels + 1.0e-6, mask=rec_obj.mask.copy(), complete=True,
            )
            dir_b_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions.copy(),
                labels=rec_obj.labels + 1.0e-9, mask=rec_obj.mask.copy(), complete=True,
            )
            write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False)
            write_job_record(ctrl_b, key, identity, ctrl_b_rec, loss, mps=False)
            write_job_record(dir_b, key, identity, dir_b_rec, loss, mps=False)
            rep = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=(ctrl_a, ctrl_b))
            self.assertFalse(rep.ok)
            self.assertTrue(any(k == "<control>" and "result.labels" in msg for k, msg in rep.mismatches))

    def test_compare_tolerance_from_rejects_zero_bound_diff_and_control_key_mismatch(self) -> None:
        # 1. Zero control bound + any 1-bit float diff in DIR_B fails.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrl_a, ctrl_b, dir_b = root / "ctrl-a", root / "ctrl-b", root / "dir-b"
            entries = _sample_record_pair()
            for key, identity, rec_obj, loss in entries:
                write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False)
                write_job_record(ctrl_b, key, identity, rec_obj, loss, mps=False)
            write_job_record(dir_b, *entries[0])
            fit_key, fit_id, fit_rec, fit_loss = entries[1]
            assert isinstance(fit_rec, ResultRecord)
            bumped_rec = ResultRecord(
                cell=fit_rec.cell, config_id=fit_rec.config_id, seed=fit_rec.seed,
                folds=fit_rec.folds, predictions=_flip_one_float64_bit(fit_rec.predictions),
                labels=fit_rec.labels.copy(), mask=fit_rec.mask.copy(), complete=True,
            )
            write_job_record(dir_b, fit_key, fit_id, bumped_rec, fit_loss, mps=False)

            rep = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=(ctrl_a, ctrl_b))
            self.assertFalse(rep.ok)
            self.assertTrue(any(k == fit_key for k, _ in rep.mismatches))

            # Same resolved dir passed twice as control pair is refused.
            same_ctrl = job_records.compare_record_dirs(ctrl_a, ctrl_b, tolerance_from=(ctrl_a, ctrl_a))
            self.assertFalse(same_ctrl.ok)
            self.assertTrue(any(k == "<control>" for k, _ in same_ctrl.mismatches))

        # 2. Control pair missing a key that DIR_A/DIR_B hold fails and names the key.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a, dir_b, ctrl_a, ctrl_b = root / "a", root / "b", root / "ca", root / "cb"
            entries = self._write_fixture_dirs(dir_a, dir_b)
            self._write_fixture_dirs(ctrl_a, ctrl_b)
            dropped = entries[1][0]
            (ctrl_b / f"{dropped}.pkl").unlink()

            rep = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=(ctrl_a, ctrl_b))
            self.assertFalse(rep.ok)
            self.assertTrue(any(k == "<control>" and dropped in reason for k, reason in rep.mismatches))
            cli = self._run_cli(dir_a, dir_b, "--tolerance-from", str(ctrl_a), str(ctrl_b))
            self.assertEqual(cli.returncode, 1)
            self.assertIn(dropped, cli.stderr)

    def test_compare_tolerance_from_repeatable_takes_max_over_pairs_and_names_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrl_1, ctrl_2, ctrl_3, mps_dir = root / "c1", root / "c2", root / "c3", root / "mps"
            entries = _sample_record_pair()
            fit_key = entries[1][0]

            for key, identity, rec_obj, loss in entries:
                write_job_record(ctrl_1, key, identity, rec_obj, loss, mps=False)
                if isinstance(rec_obj, ResultRecord):
                    def bumped(dp: float) -> ResultRecord:
                        preds = rec_obj.predictions.copy()
                        preds[0] += dp
                        return ResultRecord(
                            cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                            folds=rec_obj.folds, predictions=preds,
                            labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                        )

                    # Pair 1 (c1 vs c2): pred diff 3e-7, loss diff 6e-8.
                    # Pair 2 (c1 vs c3): pred diff 6e-7, loss diff 1.2e-7 (widens bound).
                    # MPS diff (c1 vs mps): pred diff 4.5e-7, loss diff 9e-8 (between pair 1 and pair 2).
                    write_job_record(ctrl_2, key, identity, bumped(3.0e-7), loss + np.array([6.0e-8] + [0.0] * 19), mps=False)
                    write_job_record(ctrl_3, key, identity, bumped(6.0e-7), loss + np.array([1.2e-7] + [0.0] * 19), mps=False)
                    write_job_record(
                        mps_dir, key, identity, bumped(4.5e-7), loss + np.array([9.0e-8] + [0.0] * 19),
                        mps=True, gpu_index=0, gpu_uuid="uuid-0", mps_pipe="/tmp/nvidia-mps-0", mps_pipe_live=True,
                    )
                else:
                    write_job_record(ctrl_2, key, identity, rec_obj, loss, mps=False)
                    write_job_record(ctrl_3, key, identity, rec_obj, loss, mps=False)
                    write_job_record(
                        mps_dir, key, identity, rec_obj, loss,
                        mps=True, gpu_index=0, gpu_uuid="uuid-0", mps_pipe="/tmp/nvidia-mps-0", mps_pipe_live=True,
                    )

            # With 1st pair alone: FAILS (4.5e-7 > 3.0e-7 and 9.0e-8 > 6.0e-8).
            rep_one = job_records.compare_record_dirs(
                ctrl_1, mps_dir, tolerance_from=(ctrl_1, ctrl_2), require_mps_differ=True,
            )
            self.assertFalse(rep_one.ok)
            cli_one = self._run_cli(
                ctrl_1, mps_dir, "--tolerance-from", str(ctrl_1), str(ctrl_2), "--require-mps-differ",
            )
            self.assertEqual(cli_one.returncode, 1)

            # With BOTH pairs (2nd pair widens bound): PASSES and names both pairs + bound source.
            rep_two = job_records.compare_record_dirs(
                ctrl_1, mps_dir,
                tolerance_from=((ctrl_1, ctrl_2), (ctrl_1, ctrl_3)),
                require_mps_differ=True,
            )
            self.assertTrue(rep_two.ok, rep_two.mismatches)
            self.assertEqual(len(rep_two.control_pairs), 2)
            by_field = {row.field_path: row for row in rep_two.field_tolerances}
            self.assertAlmostEqual(by_field["result.predictions"].control_bound, 6.0e-7, places=15)
            self.assertIn(str(ctrl_3), str(by_field["result.predictions"].control_source))
            self.assertAlmostEqual(by_field["train_loss"].control_bound, 1.2e-7, places=15)
            self.assertIn(str(ctrl_3), str(by_field["train_loss"].control_source))

            # CLI with all three pairs (AB, AC, BC) passes and prints every pair + overall bound source.
            cli_three = self._run_cli(
                ctrl_1, mps_dir,
                "--tolerance-from", str(ctrl_1), str(ctrl_2),
                "--tolerance-from", str(ctrl_1), str(ctrl_3),
                "--tolerance-from", str(ctrl_2), str(ctrl_3),
                "--require-mps-differ",
            )
            self.assertEqual(cli_three.returncode, 0, cli_three.stderr)
            self.assertNotIn("bit-for-bit", cli_three.stdout)
            self.assertIn("control[1]", cli_three.stdout)
            self.assertIn("control[2]", cli_three.stdout)
            self.assertIn("control[3]", cli_three.stdout)
            self.assertIn(str(ctrl_3), cli_three.stdout)
            self.assertIn(fit_key, cli_three.stdout)

            # Dropping a key from the 2nd control pair fails and names the missing key.
            (ctrl_3 / f"{fit_key}.pkl").unlink()
            rep_bad_ctrl2 = job_records.compare_record_dirs(
                ctrl_1, mps_dir, tolerance_from=((ctrl_1, ctrl_2), (ctrl_1, ctrl_3)),
            )
            self.assertFalse(rep_bad_ctrl2.ok)
            self.assertTrue(any(k == "<control>" and fit_key in reason for k, reason in rep_bad_ctrl2.mismatches))


if __name__ == "__main__":
    unittest.main()
