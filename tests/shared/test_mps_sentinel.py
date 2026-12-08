"""Tests for M3: ABACUS_6A_SENTINEL mode, v2_launch.sentinel_jobs/run_v2_sentinel, and job_records compare."""
from __future__ import annotations

import contextlib
import io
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
            p_raw=dict.fromkeys(edges, 0.01),
            q_bh=dict.fromkeys(edges, 0.05),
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
        sentinel_root = Path("/fake-run-root")
        options = {"bundle": object(), "expected": object()}
        with mock.patch("abacus_core.tuning.v2_launch.run_v2_sentinel", return_value=sentinel_root / "sentinel-records") as sentinel, \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation") as validation, \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="registry") as registry:
            env_on = {k: v for k, v in os.environ.items() if not k.startswith("ABACUS_6A_")}
            env_on["ABACUS_6A_SENTINEL"] = "1"
            env_on["ABACUS_6A_NETWORK"] = "v2"
            with mock.patch.dict(os.environ, env_on, clear=True):
                exec(v2_source, {"t6p_loaded": sentinel_bundle, "T6A_ROOT": sentinel_root})  # noqa: S102  # deliberate notebook-cell execution in test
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
                exec(v2_source, {"v2_cell_settings": {}, "v2_validation_options": options})  # noqa: S102  # deliberate notebook-cell execution in test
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
                    mps_pipe=f"/run/nvidia-mps-{idx}", mps_pipe_live=True,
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
            ("dead_pipe", "/run/nvidia-mps-0", False),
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
            ctrl_c = root / "no-mps-3"
            mps_dir = root / "mps"
            entries = _sample_record_pair()
            pred_bound = 5.0e-7
            loss_bound = 1.2e-7

            for idx, (key, identity, rec_obj, loss) in enumerate(entries):
                write_job_record(
                    ctrl_a, key, identity, rec_obj, loss,
                    mps=False, gpu_index=idx, gpu_uuid=f"uuid-{idx}",
                )
                write_job_record(
                    ctrl_c, key, identity, rec_obj, loss,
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
                    assert isinstance(rec_obj, tuple)
                    ctrl_rec = tuple(
                        ResultRecord(
                            cell=item.cell,
                            config_id=item.config_id,
                            seed=item.seed,
                            folds=item.folds,
                            predictions=item.predictions + np.array([2.0e-7, 0.0, 0.0], dtype=np.float64),
                            labels=item.labels.copy(),
                            mask=item.mask.copy(),
                            complete=item.complete,
                        )
                        for item in rec_obj
                    )
                    mps_rec = tuple(
                        ResultRecord(
                            cell=item.cell,
                            config_id=item.config_id,
                            seed=item.seed,
                            folds=item.folds,
                            predictions=item.predictions + np.array([1.5e-7, 0.0, 0.0], dtype=np.float64),
                            labels=item.labels.copy(),
                            mask=item.mask.copy(),
                            complete=item.complete,
                        )
                        for item in rec_obj
                    )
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
                    mps_pipe=f"/run/nvidia-mps-{idx}", mps_pipe_live=True,
                )

            manifest = root / "expected.json"
            manifest.write_text(
                json.dumps({"schema": "abacus-sentinel-manifest-v1", "expected_keys": [e[0] for e in entries]}) + "\n",
                encoding="utf-8",
            )

            # Default byte-identical mode still fails on the float diff.
            self.assertFalse(job_records.compare_record_dirs(ctrl_a, mps_dir).ok)

            # Tolerance mode passes with the documented 3-run triangle and all gates active.
            report = job_records.compare_record_dirs(
                ctrl_a,
                mps_dir,
                tolerance_from=((ctrl_a, ctrl_b), (ctrl_a, ctrl_c), (ctrl_b, ctrl_c)),
                require_mps_differ=True,
                require_gpus=2,
                expect_jobs=manifest,
            )
            self.assertTrue(report.ok, report.mismatches)
            self.assertTrue(report.tolerance_mode)
            by_field = {row.field_path: row for row in report.field_tolerances}
            self.assertIn("predictions", by_field)
            self.assertIn("train_loss", by_field)
            self.assertAlmostEqual(by_field["predictions"].control_max or 0.0, pred_bound, places=15)
            self.assertAlmostEqual(by_field["predictions"].control_bound or 0.0, 2.0 * pred_bound, places=15)
            self.assertAlmostEqual(by_field["predictions"].measured_diff or 0.0, 4.0e-7, places=15)
            self.assertEqual(by_field["predictions"].measured_key, entries[1][0])
            self.assertAlmostEqual(by_field["train_loss"].control_max or 0.0, loss_bound, places=15)
            self.assertAlmostEqual(by_field["train_loss"].control_bound or 0.0, 2.0 * loss_bound, places=15)
            self.assertAlmostEqual(by_field["train_loss"].measured_diff or 0.0, 1.0e-7, places=15)
            self.assertEqual(by_field["train_loss"].measured_key, entries[1][0])

            cli = self._run_cli(
                ctrl_a, mps_dir,
                "--tolerance-from", str(ctrl_a), str(ctrl_b),
                "--tolerance-from", str(ctrl_a), str(ctrl_c),
                "--tolerance-from", str(ctrl_b), str(ctrl_c),
                "--require-mps-differ", "--require-gpus", "2",
                "--expect-jobs", str(manifest),
            )
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertNotIn("bit-for-bit", cli.stdout)
            self.assertIn("predictions", cli.stdout)
            self.assertIn("train_loss", cli.stdout)
            self.assertIn("2x control_max=", cli.stdout)
            self.assertIn(entries[1][0], cli.stdout)

    def test_compare_tolerance_from_fails_when_exceeding_bound_by_one_float32_ulp(self) -> None:
        for field_name in ("predictions", "train_loss"):
            with self.subTest(field=field_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ctrl_a, ctrl_b, dir_b = root / "ctrl-a", root / "ctrl-b", root / "dir-b"
                entries = _sample_record_pair()
                ctrl_max = 5.0e-7
                scaled_bound = float(job_records.MPS_TOLERANCE_FACTOR) * ctrl_max
                over_bound = scaled_bound + float(np.spacing(np.float32(scaled_bound)))
                self.assertGreater(over_bound, scaled_bound)

                for key, identity, rec_obj, loss in entries:
                    write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
                    if isinstance(rec_obj, ResultRecord):
                        ctrl_preds = rec_obj.predictions.copy()
                        b_preds = rec_obj.predictions.copy()
                        ctrl_loss = loss.copy()
                        b_loss = loss.copy()
                        if field_name == "predictions":
                            ctrl_preds[0] += ctrl_max
                            b_preds[0] += over_bound
                        else:
                            ctrl_loss[0] += ctrl_max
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
                    write_job_record(ctrl_b, key, identity, ctrl_rec, ctrl_loss, mps=False, gpu_uuid="uuid-0")
                    write_job_record(dir_b, key, identity, b_rec, b_loss, mps=False, gpu_uuid="uuid-0")

                report = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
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

                write_job_record(ctrl_a, key, identity, base_rec, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(ctrl_b, key, identity, ctrl_rec, loss + 1.0e-2, mps=False, gpu_uuid="uuid-0")
                write_job_record(dir_b, key, identity, b_rec, loss + 5.0e-3, mps=False, gpu_uuid="uuid-0")

                report = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
                self.assertEqual({ft.field_path for ft in report.field_tolerances}, {"predictions", "train_loss"})
                if mode == "matching_nan":
                    self.assertTrue(report.ok, report.mismatches)
                    by_field = {row.field_path: row for row in report.field_tolerances}
                    self.assertIsNotNone(by_field["predictions"].control_bound)
                    self.assertIsNotNone(by_field["predictions"].measured_diff)
                    self.assertTrue(np.isfinite(by_field["predictions"].control_bound or np.nan))
                    self.assertTrue(np.isfinite(by_field["predictions"].measured_diff or np.nan))
                    self.assertAlmostEqual(by_field["predictions"].control_max or 0.0, 1.0e-2, places=15)
                    self.assertAlmostEqual(by_field["predictions"].control_bound or 0.0, 2.0e-2, places=15)
                    self.assertAlmostEqual(by_field["predictions"].measured_diff or 0.0, 5.0e-3, places=15)
                    self.assertAlmostEqual(by_field["train_loss"].control_max or 0.0, 1.0e-2, places=15)
                    self.assertAlmostEqual(by_field["train_loss"].control_bound or 0.0, 2.0e-2, places=15)
                    self.assertAlmostEqual(by_field["train_loss"].measured_diff or 0.0, 5.0e-3, places=15)
                else:
                    self.assertFalse(report.ok)
                    self.assertTrue(any(k == key for k, _ in report.mismatches))
                    if mode == "label_tiny_diff":
                        self.assertTrue(any("exact payload fields differ" in msg for _, msg in report.mismatches))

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
            write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(ctrl_b, key, identity, ctrl_b_rec, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, dir_b_rec, loss, mps=False, gpu_uuid="uuid-0")
            rep = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
            self.assertFalse(rep.ok)
            self.assertTrue(any(k == "<control>" and "exact payload fields differ" in msg for k, msg in rep.mismatches))

    def test_compare_tolerance_from_rejects_zero_bound_diff_and_control_key_mismatch(self) -> None:
        # 1. Zero control bound + any 1-bit float diff in DIR_B fails.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrl_a, ctrl_b, dir_b = root / "ctrl-a", root / "ctrl-b", root / "dir-b"
            entries = _sample_record_pair()
            for key, identity, rec_obj, loss in entries:
                write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(ctrl_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, *entries[0], gpu_uuid="uuid-0")
            fit_key, fit_id, fit_rec, fit_loss = entries[1]
            assert isinstance(fit_rec, ResultRecord)
            bumped_rec = ResultRecord(
                cell=fit_rec.cell, config_id=fit_rec.config_id, seed=fit_rec.seed,
                folds=fit_rec.folds, predictions=_flip_one_float64_bit(fit_rec.predictions),
                labels=fit_rec.labels.copy(), mask=fit_rec.mask.copy(), complete=True,
            )
            write_job_record(dir_b, fit_key, fit_id, bumped_rec, fit_loss, mps=False, gpu_uuid="uuid-0")

            rep = job_records.compare_record_dirs(ctrl_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
            self.assertFalse(rep.ok)
            self.assertTrue(any(k == fit_key for k, _ in rep.mismatches))

            # Same resolved dir passed twice as control pair is refused.
            same_ctrl = job_records.compare_record_dirs(ctrl_a, ctrl_b, tolerance_from=((ctrl_a, ctrl_a),))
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

            rep = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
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
                write_job_record(ctrl_1, key, identity, rec_obj, loss, mps=False, gpu_index=0, gpu_uuid="uuid-0")
                if isinstance(rec_obj, ResultRecord):
                    def bumped(dp: float, base: ResultRecord = rec_obj) -> ResultRecord:
                        preds = base.predictions.copy()
                        preds[0] += dp
                        return ResultRecord(
                            cell=base.cell, config_id=base.config_id, seed=base.seed,
                            folds=base.folds, predictions=preds,
                            labels=base.labels.copy(), mask=base.mask.copy(), complete=True,
                        )

                    # Pair 1 (c1 vs c2): raw max 3e-7 / 6e-8 -> 2x bound 6e-7 / 1.2e-7.
                    # Pair 2 (c1 vs c3): raw max 6e-7 / 1.2e-7 -> 2x bound 1.2e-6 / 2.4e-7 (widens bound).
                    # MPS diff (c1 vs mps): 9e-7 / 1.8e-7 (between pair 1 bound and pair 2 bound).
                    write_job_record(
                        ctrl_2, key, identity, bumped(3.0e-7), loss + np.array([6.0e-8] + [0.0] * 19),
                        mps=False, gpu_index=0, gpu_uuid="uuid-0",
                    )
                    write_job_record(
                        ctrl_3, key, identity, bumped(6.0e-7), loss + np.array([1.2e-7] + [0.0] * 19),
                        mps=False, gpu_index=0, gpu_uuid="uuid-0",
                    )
                    write_job_record(
                        mps_dir, key, identity, bumped(9.0e-7), loss + np.array([1.8e-7] + [0.0] * 19),
                        mps=True, gpu_index=0, gpu_uuid="uuid-0", mps_pipe="/run/nvidia-mps-0", mps_pipe_live=True,
                    )
                else:
                    write_job_record(ctrl_2, key, identity, rec_obj, loss, mps=False, gpu_index=0, gpu_uuid="uuid-0")
                    write_job_record(ctrl_3, key, identity, rec_obj, loss, mps=False, gpu_index=0, gpu_uuid="uuid-0")
                    write_job_record(
                        mps_dir, key, identity, rec_obj, loss,
                        mps=True, gpu_index=0, gpu_uuid="uuid-0", mps_pipe="/run/nvidia-mps-0", mps_pipe_live=True,
                    )

            # With 1st pair alone (general tool mode): FAILS (9e-7 > 6e-7 and 1.8e-7 > 1.2e-7).
            rep_one = job_records.compare_record_dirs(
                ctrl_1, mps_dir, tolerance_from=((ctrl_1, ctrl_2),),
            )
            self.assertFalse(rep_one.ok)
            cli_one = self._run_cli(ctrl_1, mps_dir, "--tolerance-from", str(ctrl_1), str(ctrl_2))
            self.assertEqual(cli_one.returncode, 1)

            # With BOTH pairs (2nd pair widens bound; general tool mode): PASSES and names both pairs + bound source.
            rep_two = job_records.compare_record_dirs(
                ctrl_1, mps_dir,
                tolerance_from=((ctrl_1, ctrl_2), (ctrl_1, ctrl_3)),
            )
            self.assertTrue(rep_two.ok, rep_two.mismatches)
            self.assertEqual(len(rep_two.control_pairs), 2)
            by_field = {row.field_path: row for row in rep_two.field_tolerances}
            self.assertAlmostEqual(by_field["predictions"].control_max or 0.0, 6.0e-7, places=15)
            self.assertAlmostEqual(by_field["predictions"].control_bound or 0.0, 1.2e-6, places=15)
            self.assertIn(str(ctrl_3), str(by_field["predictions"].control_source))
            self.assertAlmostEqual(by_field["train_loss"].control_max or 0.0, 1.2e-7, places=15)
            self.assertAlmostEqual(by_field["train_loss"].control_bound or 0.0, 2.4e-7, places=15)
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

    def test_compare_tolerance_from_requires_no_mps_controls_and_refuses_dir_b_control(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a, dir_b, ctrl_a, ctrl_b = root / "a", root / "b", root / "ca", root / "cb"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)

            write_job_record(dir_a, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=True, gpu_uuid="uuid-0", mps_pipe="/run/p0", mps_pipe_live=True)
            write_job_record(ctrl_a, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            # Control B with mps=True must fail even when require_mps_differ=False.
            write_job_record(ctrl_b, key, identity, rec_obj, loss, mps=True, gpu_uuid="uuid-0")
            rep_mps_ctrl = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
            self.assertFalse(rep_mps_ctrl.ok)
            self.assertTrue(any(k == "<control>" for k, _ in rep_mps_ctrl.mismatches))

            # Control with mps=False but live MPS pipe must also fail without require_mps_differ.
            ctrl_live = root / "c-live"
            write_job_record(
                ctrl_live, key, identity, rec_obj, loss,
                mps=False, gpu_uuid="uuid-0", mps_pipe="/run/p0", mps_pipe_live=True,
            )
            rep_live_ctrl = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=((ctrl_a, ctrl_live),))
            self.assertFalse(rep_live_ctrl.ok)
            self.assertTrue(any(k == "<control>" for k, _ in rep_live_ctrl.mismatches))

            # Control dir resolving to dir_b (direct, trailing slash, or symlink) must fail even if dir_b has mps=False.
            dir_b_nomps = root / "b-nomps"
            write_job_record(dir_b_nomps, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            b_link = root / "b-symlink"
            b_link.symlink_to(dir_b_nomps)
            for bad_ctrl in (dir_b_nomps, Path(f"{dir_b_nomps}/"), b_link):
                with self.subTest(bad_ctrl=str(bad_ctrl)):
                    rep_direct = job_records.compare_record_dirs(dir_a, dir_b_nomps, tolerance_from=((ctrl_a, bad_ctrl),))
                    self.assertFalse(rep_direct.ok)
                    self.assertTrue(any(k == "<control>" for k, _ in rep_direct.mismatches))
                    rep_swapped = job_records.compare_record_dirs(dir_a, dir_b_nomps, tolerance_from=((bad_ctrl, ctrl_a),))
                    self.assertFalse(rep_swapped.ok)
                    self.assertTrue(any(k == "<control>" for k, _ in rep_swapped.mismatches))

    def test_compare_tolerance_from_requires_controls_match_dir_a_payload_schema(self) -> None:
        for mode in ("control_different_labels", "control_float32_predictions", "control_nan_mismatch"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dir_a, dir_b, ctrl_a, ctrl_b = root / "a", root / "b", root / "ca", root / "cb"
                key, identity, rec_obj, loss = _sample_record_pair()[1]
                assert isinstance(rec_obj, ResultRecord)

                b_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=rec_obj.predictions + 0.5,
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                write_job_record(dir_a, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(dir_b, key, identity, b_rec, loss, mps=False, gpu_uuid="uuid-0")

                ca_preds = rec_obj.predictions.copy()
                cb_preds = rec_obj.predictions + 1.0
                c_labels = rec_obj.labels.copy()
                if mode == "control_different_labels":
                    c_labels = c_labels + 99.0
                elif mode == "control_float32_predictions":
                    ca_preds = ca_preds.astype(np.float32)  # type: ignore[assignment]
                    cb_preds = cb_preds.astype(np.float32)  # type: ignore[assignment]
                elif mode == "control_nan_mismatch":
                    ca_preds[0] = np.nan
                    cb_preds[0] = np.nan
                ca_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=ca_preds,
                    labels=c_labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                cb_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=cb_preds,
                    labels=c_labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                write_job_record(ctrl_a, key, identity, ca_rec, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(ctrl_b, key, identity, cb_rec, loss, mps=False, gpu_uuid="uuid-0")

                rep = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=((ctrl_a, ctrl_b),))
                self.assertFalse(rep.ok)
                self.assertTrue(any(k == "<control>" for k, _ in rep.mismatches))

    def test_compare_tolerance_from_rejects_float64_difference_overflow(self) -> None:
        big = float(np.finfo(np.float64).max)
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        assert isinstance(rec_obj, ResultRecord)

        def make_rec(val: float) -> ResultRecord:
            preds = rec_obj.predictions.copy()
            preds[0] = val
            return ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=preds,
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
            )

        # Codex's case: controls (F, -F/4, F) overflow to inf; measured -F overflows to inf.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, dir_b = root / "c1", root / "c2", root / "c3", root / "b"
            write_job_record(c1, key, identity, make_rec(big), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, make_rec(-big / 4.0), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c3, key, identity, make_rec(big), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, make_rec(-big), loss, mps=False, gpu_uuid="uuid-0")

            rep = job_records.compare_record_dirs(
                c1, dir_b, tolerance_from=((c1, c2), (c1, c3), (c2, c3)),
            )
            self.assertFalse(rep.ok)
            self.assertTrue(any("overflow" in msg.lower() for _, msg in rep.mismatches), rep.mismatches)
            cli = self._run_cli(
                c1, dir_b,
                "--tolerance-from", str(c1), str(c2),
                "--tolerance-from", str(c1), str(c3),
                "--tolerance-from", str(c2), str(c3),
            )
            self.assertEqual(cli.returncode, 1)
            self.assertIn("overflow", cli.stderr.lower())

        # Measured-only overflow when controls have a finite difference.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            write_job_record(c1, key, identity, make_rec(0.6 * big), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, make_rec(0.1 * big), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, make_rec(-0.6 * big), loss, mps=False, gpu_uuid="uuid-0")

            rep_ab = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_ab.ok)
            self.assertTrue(any(k == key and "overflow" in msg.lower() for k, msg in rep_ab.mismatches), rep_ab.mismatches)

    def test_compare_tolerance_from_rejects_duplicate_pairs_and_foreign_control_gpu_uuid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, dir_b = root / "c1", root / "c2", root / "c3", root / "b"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)

            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box-a-1")
            write_job_record(c2, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box-a-1")
            write_job_record(c3, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-foreign-99")
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box-a-1")

            # Same-box control passes.
            self.assertTrue(job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),)).ok)

            # Pair with same resolved dir via symlink is rejected.
            c1_link = root / "c1-link"
            c1_link.symlink_to(c1)
            rep_same = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c1_link),))
            self.assertFalse(rep_same.ok)
            self.assertTrue(any(k == "<control>" for k, _ in rep_same.mismatches))

            # Duplicate pair (same order) and reversed duplicate pair (including via symlink) are rejected.
            for pairs in (((c1, c2), (c1, c2)), ((c1, c2), (c2, c1)), ((c1, c2), (c2, c1_link))):
                with self.subTest(pairs=pairs):
                    rep_dup = job_records.compare_record_dirs(c1, dir_b, tolerance_from=pairs)
                    self.assertFalse(rep_dup.ok)
                    self.assertTrue(any(k == "<control>" and "duplicate" in msg.lower() for k, msg in rep_dup.mismatches))

            # Foreign GPU UUID in control is rejected and named.
            rep_foreign = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c3),))
            self.assertFalse(rep_foreign.ok)
            self.assertTrue(
                any(k == "<control>" and "GPU-foreign-99" in msg for k, msg in rep_foreign.mismatches),
                rep_foreign.mismatches,
            )
            cli_foreign = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c3))
            self.assertEqual(cli_foreign.returncode, 1)
            self.assertIn("GPU-foreign-99", cli_foreign.stderr)

    def test_compare_tolerance_from_reports_unmeasured_and_missing_control_without_pass(self) -> None:
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        assert isinstance(rec_obj, ResultRecord)

        # Case 1: exact-field failure on DIR_A vs DIR_B returns before measuring floats -> "unmeasured", no "[PASS]".
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            c2_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions + 1.0e-3,
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
            )
            bad_label_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions.copy(),
                labels=rec_obj.labels + 1.0, mask=rec_obj.mask.copy(), complete=True,
            )
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, c2_rec, loss + 1.0e-3, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, bad_label_rec, loss, mps=False, gpu_uuid="uuid-0")

            rep = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep.ok)
            self.assertTrue(rep.field_tolerances)
            for row in rep.field_tolerances:
                self.assertIsNone(row.measured_diff)
            cli = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli.returncode, 1)
            self.assertIn("unmeasured", cli.stderr)
            self.assertNotIn("[PASS]", cli.stderr)

        # Case 2: control fails exact field so no control bound exists -> "missing control", no "[PASS]".
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            bad_ctrl_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions.copy(),
                labels=rec_obj.labels + 1.0, mask=rec_obj.mask.copy(), complete=True,
            )
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, bad_ctrl_rec, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")

            rep = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep.ok)
            self.assertTrue(rep.field_tolerances)
            for row in rep.field_tolerances:
                self.assertIsNone(row.control_bound)
            cli = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli.returncode, 1)
            self.assertIn("missing control", cli.stderr)
            self.assertNotIn("[PASS]", cli.stderr)

    def test_compare_tolerance_from_enforces_optional_gates_failing_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, mps_dir, nomps_b, dead_b = (
                root / "c1", root / "c2", root / "c3", root / "mps", root / "nomps-b", root / "dead-b",
            )
            entries = _sample_record_pair()
            for idx, (key, identity, rec_obj, loss) in enumerate(entries):
                write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid=f"uuid-{idx}")
                write_job_record(c2, key, identity, rec_obj, loss, mps=False, gpu_uuid=f"uuid-{idx}")
                write_job_record(c3, key, identity, rec_obj, loss, mps=False, gpu_uuid=f"uuid-{idx}")
                write_job_record(
                    mps_dir, key, identity, rec_obj, loss,
                    mps=True, gpu_uuid=f"uuid-{idx}", mps_pipe=f"/run/p-{idx}", mps_pipe_live=True,
                )
                write_job_record(nomps_b, key, identity, rec_obj, loss, mps=False, gpu_uuid=f"uuid-{idx}")
                write_job_record(
                    dead_b, key, identity, rec_obj, loss,
                    mps=True, gpu_uuid=f"uuid-{idx}", mps_pipe=f"/run/p-{idx}", mps_pipe_live=False,
                )

            tri = ((c1, c2), (c1, c3), (c2, c3))
            # Baseline passes with valid gates and documented 3-pair triangle.
            self.assertTrue(
                job_records.compare_record_dirs(
                    c1, mps_dir, tolerance_from=tri, require_mps_differ=True, require_gpus=2,
                ).ok
            )

            # 1. --expect-jobs mismatch fails in tolerance mode.
            bad_manifest = root / "bad-manifest.json"
            bad_manifest.write_text(
                json.dumps({"expected_keys": [e[0] for e in entries] + ["missing-extra-key"]}),
                encoding="utf-8",
            )
            rep_exp = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=tri, expect_jobs=bad_manifest,
            )
            self.assertFalse(rep_exp.ok)
            self.assertTrue(any(k == "<expect>" for k, _ in rep_exp.mismatches))
            cli_exp = self._run_cli(
                c1, mps_dir, "--tolerance-from", str(c1), str(c2), "--expect-jobs", str(bad_manifest),
            )
            self.assertEqual(cli_exp.returncode, 1)

            # 2. --require-gpus short fails in tolerance mode.
            rep_gpu = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=tri, require_gpus=3,
            )
            self.assertFalse(rep_gpu.ok)
            self.assertTrue(any(k == "<gpus>" for k, _ in rep_gpu.mismatches))
            cli_gpu = self._run_cli(
                c1, mps_dir, "--tolerance-from", str(c1), str(c2), "--require-gpus", "3",
            )
            self.assertEqual(cli_gpu.returncode, 1)

            # 3. --require-mps-differ wrong roles / dead pipe fail in tolerance mode.
            for bad_b in (nomps_b, dead_b):
                rep_mps = job_records.compare_record_dirs(
                    c1, bad_b, tolerance_from=tri, require_mps_differ=True,
                )
                self.assertFalse(rep_mps.ok)
                self.assertTrue(any(k == "<mps>" for k, _ in rep_mps.mismatches))
                cli_mps = self._run_cli(
                    c1, bad_b,
                    "--tolerance-from", str(c1), str(c2),
                    "--tolerance-from", str(c1), str(c3),
                    "--tolerance-from", str(c2), str(c3),
                    "--require-mps-differ",
                )
                self.assertEqual(cli_mps.returncode, 1)

    def test_compare_tolerance_from_three_pairs_only_bc_admits_measured_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, mps_dir = root / "ctrl-A", root / "ctrl-B", root / "ctrl-C", root / "mps"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)

            def shift(dp: float) -> ResultRecord:
                preds = rec_obj.predictions.copy()
                preds[0] += dp
                return ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=preds,
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )

            # A=0, B=+4e-7, C=-4e-7 -> |A-B|=4e-7 (2x=8e-7), |A-C|=4e-7 (2x=8e-7), |B-C|=8e-7 (2x=1.6e-6);
            # MPS=+1.2e-6 / +1.2e-7 (admitted ONLY by BC's 2x bound).
            write_job_record(c1, key, identity, shift(0.0), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, shift(4.0e-7), loss + 4.0e-8, mps=False, gpu_uuid="uuid-0")
            write_job_record(c3, key, identity, shift(-4.0e-7), loss - 4.0e-8, mps=False, gpu_uuid="uuid-0")
            write_job_record(
                mps_dir, key, identity, shift(1.2e-6), loss + 1.2e-7,
                mps=True, gpu_uuid="uuid-0", mps_pipe="/run/p0", mps_pipe_live=True,
            )

            # AB + AC alone reject (2x bound=8e-7 < 1.2e-6; general tool mode).
            rep_ab_ac = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=((c1, c2), (c1, c3)),
            )
            self.assertFalse(rep_ab_ac.ok)

            # AB + AC + BC pass, with raw max 8e-7 / 8e-8 (2x bound 1.6e-6 / 1.6e-7) sourced specifically from BC.
            rep_all = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=((c1, c2), (c1, c3), (c2, c3)), require_mps_differ=True,
            )
            self.assertTrue(rep_all.ok, rep_all.mismatches)
            by_field = {row.field_path: row for row in rep_all.field_tolerances}
            self.assertIn("predictions", by_field)
            self.assertAlmostEqual(by_field["predictions"].control_max or 0.0, 8.0e-7, places=15)
            self.assertAlmostEqual(by_field["predictions"].control_bound or 0.0, 1.6e-6, places=15)
            self.assertEqual(by_field["predictions"].control_source, f"{c2} vs {c3}")
            self.assertAlmostEqual(by_field["train_loss"].control_max or 0.0, 8.0e-8, places=15)
            self.assertAlmostEqual(by_field["train_loss"].control_bound or 0.0, 1.6e-7, places=15)
            self.assertEqual(by_field["train_loss"].control_source, f"{c2} vs {c3}")

            cli = self._run_cli(
                c1, mps_dir,
                "--tolerance-from", str(c1), str(c2),
                "--tolerance-from", str(c1), str(c3),
                "--tolerance-from", str(c2), str(c3),
                "--require-mps-differ",
            )
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn(f"source={c2} vs {c3}", cli.stdout)

    def test_compare_tolerance_from_boundary_equality_checkpoint_max_and_inf_sign(self) -> None:
        # 1. Exact equality (measured == 2x control_max) and (zero bound == zero diff) both pass.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)
            ctrl_shift = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions + np.array([5.0e-7, 0.0, 0.0]),
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
            )
            exact_2x = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions + np.array([1.0e-6, 0.0, 0.0]),
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
            )
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, ctrl_shift, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, exact_2x, loss, mps=False, gpu_uuid="uuid-0")
            rep_eq = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertTrue(rep_eq.ok, rep_eq.mismatches)

        # 2. 2-item checkpoint tuple: item 0 exceeds bound, item 1 is within bound -> must FAIL.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            head = HeadSpec(3, 12)
            neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=3, weight_decay=0.1, rgat_layers=1)
            cell_cpi = Cell(horizon=1, supervision="cpi_only")
            ckpt_job = ("checkpoints", None, "cpu", cell_cpi, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (10, 20))
            ckpt_id = job_identity(ckpt_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
            ckpt_key = job_key(ckpt_id)
            loss = np.linspace(1.25, 0.5, 20, dtype=np.float64)
            ckpt_tuple = (
                ResultRecord(
                    cell=cell_cpi, config_id="V2A-D1-R003-W01-E010", seed=0, folds=(0,),
                    predictions=np.array([0.1, 0.2, 0.3], dtype=np.float64),
                    labels=np.array([0.15, 0.25, 0.35], dtype=np.float64),
                    mask=np.array([True, True, False], dtype=np.bool_), complete=True,
                ),
                ResultRecord(
                    cell=cell_cpi, config_id="V2A-D1-R003-W01-E020", seed=0, folds=(0,),
                    predictions=np.array([0.4, 0.5, 0.6], dtype=np.float64),
                    labels=np.array([0.45, 0.55, 0.65], dtype=np.float64),
                    mask=np.array([True, True, False], dtype=np.bool_), complete=True,
                ),
            )

            def shift_ckpt(d0: float, d1: float) -> tuple[ResultRecord, ResultRecord]:
                out = []
                for rec_item, delta in zip(ckpt_tuple, (d0, d1), strict=True):
                    preds = rec_item.predictions.copy()
                    preds[0] += delta
                    out.append(ResultRecord(
                        cell=rec_item.cell, config_id=rec_item.config_id, seed=rec_item.seed,
                        folds=rec_item.folds, predictions=preds,
                        labels=rec_item.labels.copy(), mask=rec_item.mask.copy(), complete=True,
                    ))
                return (out[0], out[1])

            write_job_record(c1, ckpt_key, ckpt_id, ckpt_tuple, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, ckpt_key, ckpt_id, shift_ckpt(3.0e-7, 3.0e-7), loss, mps=False, gpu_uuid="uuid-0")
            # 2x bound is 6e-7: item 0 (7e-7) exceeds while item 1 (1e-7) does not -> must FAIL.
            write_job_record(dir_b, ckpt_key, ckpt_id, shift_ckpt(7.0e-7, 1.0e-7), loss, mps=False, gpu_uuid="uuid-0")
            rep_ckpt = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_ckpt.ok)
            self.assertTrue(any(k == ckpt_key for k, _ in rep_ckpt.mismatches))

            # 2-item checkpoint tuple passing case: raw max 6e-7 -> 2x bound 1.2e-6 admits item 0 (8e-7).
            c2_wide, b_pass = root / "c2-wide", root / "b-pass"
            write_job_record(c2_wide, ckpt_key, ckpt_id, shift_ckpt(3.0e-7, 6.0e-7), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(b_pass, ckpt_key, ckpt_id, shift_ckpt(8.0e-7, 2.0e-7), loss, mps=False, gpu_uuid="uuid-0")
            rep_ckpt_ok = job_records.compare_record_dirs(c1, b_pass, tolerance_from=((c1, c2_wide),))
            self.assertTrue(rep_ckpt_ok.ok, rep_ckpt_ok.mismatches)
            by_field = {row.field_path: row for row in rep_ckpt_ok.field_tolerances}
            self.assertAlmostEqual(by_field["predictions"].control_max or 0.0, 6.0e-7, places=15)
            self.assertAlmostEqual(by_field["predictions"].control_bound or 0.0, 1.2e-6, places=15)
            self.assertAlmostEqual(by_field["predictions"].measured_diff or 0.0, 8.0e-7, places=15)

        # 3. +Inf vs -Inf position mismatch fails; matching +Inf/-Inf positions pass.
        for mode in ("inf_sign_mismatch", "inf_sign_match"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                c1, c2, dir_b = root / "c1", root / "c2", root / "b"
                key, identity, rec_obj, loss = _sample_record_pair()[1]
                assert isinstance(rec_obj, ResultRecord)

                base_preds = rec_obj.predictions.copy()
                base_preds[0] = np.inf
                base_preds[1] = -np.inf
                c2_preds = base_preds.copy()
                c2_preds[2] += 1.0e-5
                b_preds = base_preds.copy()
                b_preds[2] += 5.0e-6
                if mode == "inf_sign_mismatch":
                    b_preds[0] = -np.inf

                def mk(p: np.ndarray, base: ResultRecord = rec_obj) -> ResultRecord:
                    return ResultRecord(
                        cell=base.cell, config_id=base.config_id, seed=base.seed,
                        folds=base.folds, predictions=p,
                        labels=base.labels.copy(), mask=base.mask.copy(), complete=True,
                    )

                write_job_record(c1, key, identity, mk(base_preds), loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(c2, key, identity, mk(c2_preds), loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(dir_b, key, identity, mk(b_preds), loss, mps=False, gpu_uuid="uuid-0")
                rep_inf = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
                if mode == "inf_sign_match":
                    self.assertTrue(rep_inf.ok, rep_inf.mismatches)
                else:
                    self.assertFalse(rep_inf.ok)
                    self.assertTrue(any(k == key and "inf" in msg.lower() for k, msg in rep_inf.mismatches))

    def test_compare_tolerance_from_rejects_bad_container_early_returns_and_corrupt_or_incomplete_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")

            # 1. str / bytes / Path / empty sequence / bare pair passed as tolerance_from raises ContractViolation.
            for bad_arg in ("ab", b"ab", Path("ab"), (), (c1, c2)):
                with self.subTest(bad_arg=bad_arg), self.assertRaises(ContractViolation):
                    job_records.compare_record_dirs(c1, dir_b, tolerance_from=bad_arg)  # type: ignore[arg-type]

            # 2. Early returns in tolerance mode preserve tolerance_mode=True.
            rep_bad_expect = job_records.compare_record_dirs(
                c1, dir_b, expect_jobs=root / "missing-manifest.json", tolerance_from=((c1, c2),),
            )
            self.assertFalse(rep_bad_expect.ok)
            self.assertTrue(rep_bad_expect.tolerance_mode)

            empty_a, empty_b = root / "empty-a", root / "empty-b"
            empty_a.mkdir()
            empty_b.mkdir()
            rep_empty = job_records.compare_record_dirs(empty_a, empty_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_empty.ok)
            self.assertTrue(rep_empty.tolerance_mode)

            # 3. Missing control dir fails with tolerance_mode=True.
            rep_missing_ctrl = job_records.compare_record_dirs(
                c1, dir_b, tolerance_from=((c1, root / "no-such-ctrl"),),
            )
            self.assertFalse(rep_missing_ctrl.ok)
            self.assertTrue(rep_missing_ctrl.tolerance_mode)
            self.assertTrue(any(k == "<control>" for k, _ in rep_missing_ctrl.mismatches))

            # 4. Corrupt control record fails with tolerance_mode=True.
            ctrl_corrupt = root / "ctrl-corrupt"
            corrupt_path = write_job_record(ctrl_corrupt, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            raw = bytearray(corrupt_path.read_bytes())
            raw[-1] ^= 0x01
            corrupt_path.write_bytes(bytes(raw))
            rep_corrupt = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, ctrl_corrupt),))
            self.assertFalse(rep_corrupt.ok)
            self.assertTrue(rep_corrupt.tolerance_mode)
            self.assertTrue(any(k == "<control>" for k, _ in rep_corrupt.mismatches))

            # 5. Incomplete control record (complete=False or short train_loss) fails with the completeness diagnostic.
            ctrl_incomplete = root / "ctrl-incomplete"
            inc_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                folds=rec_obj.folds, predictions=rec_obj.predictions.copy(),
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=False,
            )
            write_job_record(ctrl_incomplete, key, identity, inc_rec, loss, mps=False, gpu_uuid="uuid-0")
            rep_inc = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, ctrl_incomplete),))
            self.assertFalse(rep_inc.ok)
            self.assertTrue(any(k == "<control>" and "incomplete" in msg for k, msg in rep_inc.mismatches))

            ctrl_short_loss = root / "ctrl-short-loss"
            write_job_record(ctrl_short_loss, key, identity, rec_obj, loss[:5], mps=False, gpu_uuid="uuid-0")
            rep_short = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, ctrl_short_loss),))
            self.assertFalse(rep_short.ok)
            self.assertTrue(
                any(k == "<control>" and "incomplete train_loss length" in msg for k, msg in rep_short.mismatches),
                rep_short.mismatches,
            )

    def test_compare_tolerance_factor_pinned_at_two_and_scales_bound(self) -> None:
        self.assertEqual(job_records.MPS_TOLERANCE_FACTOR, 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, mid_b, over_b = root / "c1", root / "c2", root / "mid-b", root / "over-b"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)

            ctrl_max = 5.0e-7
            mid_diff = 7.5e-7  # strictly between 1x (5e-7) and 2x (1e-6)
            over_2x = 1.0e-6 + float(np.spacing(np.float32(1.0e-6)))

            def shift(dp: float) -> ResultRecord:
                preds = rec_obj.predictions.copy()
                preds[0] += dp
                return ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed,
                    folds=rec_obj.folds, predictions=preds,
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )

            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, shift(ctrl_max), loss + ctrl_max, mps=False, gpu_uuid="uuid-0")
            write_job_record(mid_b, key, identity, shift(mid_diff), loss + mid_diff, mps=False, gpu_uuid="uuid-0")
            write_job_record(over_b, key, identity, shift(over_2x), loss + over_2x, mps=False, gpu_uuid="uuid-0")

            # Between 1x and 2x: FAILS when factor is forced to 1.
            with mock.patch.object(job_records, "MPS_TOLERANCE_FACTOR", 1):
                rep_1x = job_records.compare_record_dirs(c1, mid_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_1x.ok)
            self.assertTrue(any(k == key for k, _ in rep_1x.mismatches))

            # Between 1x and 2x: PASSES at default factor 2, reporting both raw control_max and 2x bound.
            rep_2x = job_records.compare_record_dirs(c1, mid_b, tolerance_from=((c1, c2),))
            self.assertTrue(rep_2x.ok, rep_2x.mismatches)
            by_field = {row.field_path: row for row in rep_2x.field_tolerances}
            for field in ("predictions", "train_loss"):
                self.assertAlmostEqual(by_field[field].control_max or 0.0, ctrl_max, places=15)
                self.assertAlmostEqual(by_field[field].control_bound or 0.0, 2.0 * ctrl_max, places=15)
                self.assertAlmostEqual(by_field[field].measured_diff or 0.0, mid_diff, places=15)

            cli_ok = self._run_cli(c1, mid_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli_ok.returncode, 0, cli_ok.stderr)
            self.assertIn("2x control_max=", cli_ok.stdout)
            self.assertIn(repr(by_field["predictions"].control_bound), cli_ok.stdout)
            self.assertIn(repr(by_field["predictions"].control_max), cli_ok.stdout)

            # Just over 2x: FAILS at default factor 2.
            rep_over = job_records.compare_record_dirs(c1, over_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_over.ok)
            self.assertTrue(any(k == key for k, _ in rep_over.mismatches))
            cli_over = self._run_cli(c1, over_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli_over.returncode, 1)
            self.assertIn("2x control_max=", cli_over.stderr)

    def test_compare_tolerance_from_same_box_against_dir_b_and_requires_uuids(self) -> None:
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        assert isinstance(rec_obj, ResultRecord)

        # 1. Controls + DIR_A on box 1, MPS (DIR_B) on box 2 -> must FAIL.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            write_job_record(c2, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            write_job_record(
                dir_b, key, identity, rec_obj, loss,
                mps=True, gpu_uuid="GPU-box2-0", mps_pipe="/run/p0", mps_pipe_live=True,
            )
            rep = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep.ok)
            self.assertTrue(any("GPU-box1-0" in msg for _, msg in rep.mismatches), rep.mismatches)

        # 2. Missing gpu_uuid on every side (all None) or on a control record -> must FAIL in tolerance mode.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            write_job_record(c1, key, identity, rec_obj, loss, mps=False)
            write_job_record(c2, key, identity, rec_obj, loss, mps=False)
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=False)
            rep_none = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_none.ok)
            self.assertTrue(any("gpu_uuid" in msg for _, msg in rep_none.mismatches), rep_none.mismatches)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            write_job_record(c2, key, identity, rec_obj, loss, mps=False)
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            rep_ctrl_none = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_ctrl_none.ok)
            self.assertTrue(any(k == "<control>" and "gpu_uuid" in msg for k, msg in rep_ctrl_none.mismatches))

        # 3. Missing gpu_uuid on dir_a alone (controls and dir_b carry UUIDs) -> must FAIL.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a, c1, c2, dir_b = root / "a", root / "c1", root / "c2", root / "b"
            write_job_record(dir_a, key, identity, rec_obj, loss, mps=False)
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            write_job_record(c2, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            write_job_record(dir_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="GPU-box1-0")
            rep_a_none = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_a_none.ok)
            self.assertTrue(any(k == "<gpus>" and "gpu_uuid" in msg for k, msg in rep_a_none.mismatches))

    def test_compare_tolerance_from_rejects_empty_evidence_and_unsupported_float_dtypes(self) -> None:
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        assert isinstance(rec_obj, ResultRecord)

        # 1. Zero-length predictions -> FAIL (no finite elements).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            empty_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                predictions=np.array([], dtype=np.float64),
                labels=np.array([], dtype=np.float64),
                mask=np.array([], dtype=np.bool_), complete=True,
            )
            for d in (c1, c2, dir_b):
                write_job_record(d, key, identity, empty_rec, loss, mps=False, gpu_uuid="uuid-0")
            rep_empty = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_empty.ok)
            self.assertTrue(any("finite" in msg.lower() for _, msg in rep_empty.mismatches), rep_empty.mismatches)

        # 2. Empty checkpoint tuple -> FAIL.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            head = HeadSpec(3, 12)
            neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=3, weight_decay=0.1, rgat_layers=1)
            cell_cpi = Cell(horizon=1, supervision="cpi_only")
            empty_ckpt_job = ("checkpoints", None, "cpu", cell_cpi, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, ())
            ec_id = job_identity(empty_ckpt_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
            ec_key = job_key(ec_id)
            for d in (c1, c2, dir_b):
                write_job_record(d, ec_key, ec_id, (), loss, mps=False, gpu_uuid="uuid-0")
            rep_ec = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_ec.ok)
            self.assertTrue(any("empty" in msg.lower() for _, msg in rep_ec.mismatches), rep_ec.mismatches)

        # 3. Unsupported float dtype (float16, plus longdouble where distinct from float64) -> FAIL.
        bad_dtypes: list[np.dtype[np.floating]] = [np.dtype(np.float16)]
        if np.dtype(np.longdouble) != np.dtype(np.float64):
            bad_dtypes.append(np.dtype(np.longdouble))
        for bad_dt in bad_dtypes:
            with self.subTest(dtype=str(bad_dt)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                c1, c2, dir_b = root / "c1", root / "c2", root / "b"
                bad_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=rec_obj.predictions.astype(bad_dt),  # type: ignore[arg-type]
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                for d in (c1, c2, dir_b):
                    write_job_record(d, key, identity, bad_rec, loss, mps=False, gpu_uuid="uuid-0")
                rep_dt = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
                self.assertFalse(rep_dt.ok)
                self.assertTrue(any("dtype" in msg.lower() for _, msg in rep_dt.mismatches), rep_dt.mismatches)

    def test_compare_tolerance_from_rejects_inf_vs_finite_per_sign(self) -> None:
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        assert isinstance(rec_obj, ResultRecord)
        for sign_name, inf_val in (("posinf_vs_finite", np.inf), ("neginf_vs_finite", -np.inf)):
            with self.subTest(case=sign_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                c1, c2, dir_b = root / "c1", root / "c2", root / "b"
                a_preds = rec_obj.predictions.copy()
                a_preds[0] = inf_val
                b_preds = rec_obj.predictions.copy()
                b_preds[0] = 0.5
                a_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=a_preds, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                b_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=b_preds, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                write_job_record(c1, key, identity, a_rec, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(c2, key, identity, a_rec, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(dir_b, key, identity, b_rec, loss, mps=False, gpu_uuid="uuid-0")
                rep = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
                self.assertFalse(rep.ok)
                self.assertTrue(any(k == key and "inf" in msg.lower() for k, msg in rep.mismatches), rep.mismatches)

    def test_compare_tolerance_from_requires_three_pair_triangle_under_require_mps_differ(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, c4, mps_dir = root / "c1", root / "c2", root / "c3", root / "c4", root / "mps"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)
            for d in (c1, c2, c3, c4):
                write_job_record(d, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(
                mps_dir, key, identity, rec_obj, loss,
                mps=True, gpu_uuid="uuid-0", mps_pipe="/run/p0", mps_pipe_live=True,
            )

            # Without --require-mps-differ, one pair is allowed (general tool).
            self.assertTrue(job_records.compare_record_dirs(c1, mps_dir, tolerance_from=((c1, c2),)).ok)

            # With --require-mps-differ: 1 pair -> FAIL; 2 pairs -> FAIL; 3 pairs over 4 dirs -> FAIL;
            # 3-pair triangle not including DIR_A -> FAIL.
            for label, pairs in (
                ("one_pair", ((c1, c2),)),
                ("two_pairs", ((c1, c2), (c1, c3))),
                ("four_dirs", ((c1, c2), (c1, c3), (c2, c4))),
                ("triangle_without_dir_a", ((c2, c3), (c2, c4), (c3, c4))),
            ):
                with self.subTest(case=label):
                    rep = job_records.compare_record_dirs(
                        c1, mps_dir, tolerance_from=pairs, require_mps_differ=True,
                    )
                    self.assertFalse(rep.ok)
                    self.assertTrue(any(k == "<control>" for k, _ in rep.mismatches), rep.mismatches)

            # Documented triangle (AB, AC, BC) including DIR_A -> PASS.
            rep_ok = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=((c1, c2), (c1, c3), (c2, c3)), require_mps_differ=True,
            )
            self.assertTrue(rep_ok.ok, rep_ok.mismatches)

    def test_compare_tolerance_from_never_prints_pass_when_not_ok_and_uses_repr_precision(self) -> None:
        entries = _sample_record_pair()
        # 1. Two records: record 0 measurable within bound, record 1 has a label mismatch -> NO [PASS] anywhere.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            for idx, (key, identity, rec_obj, loss) in enumerate(entries):
                write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
                write_job_record(c2, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
                if idx == 1:
                    assert isinstance(rec_obj, ResultRecord)
                    bad = ResultRecord(
                        cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                        predictions=rec_obj.predictions.copy(),
                        labels=rec_obj.labels + 1.0, mask=rec_obj.mask.copy(), complete=True,
                    )
                    write_job_record(dir_b, key, identity, bad, loss, mps=False, gpu_uuid="uuid-0")
                else:
                    write_job_record(dir_b, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            cli = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli.returncode, 1)
            self.assertNotIn("[PASS]", cli.stderr)
            self.assertNotIn("[PASS]", cli.stdout)

        # 2. Key missing from all dirs via --expect-jobs -> NO [PASS] anywhere.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            for key, identity, rec_obj, loss in entries:
                for d in (c1, c2, dir_b):
                    write_job_record(d, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            manifest = root / "expect.json"
            manifest.write_text(json.dumps({"expected_keys": [e[0] for e in entries] + ["absent-key"]}), encoding="utf-8")
            cli = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c2), "--expect-jobs", str(manifest))
            self.assertEqual(cli.returncode, 1)
            self.assertNotIn("[PASS]", cli.stderr)
            self.assertNotIn("[PASS]", cli.stdout)

        # 3. Report prints full repr() round-trip precision (not truncated to 9 decimals).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            key, identity, rec_obj, loss = entries[1]
            assert isinstance(rec_obj, ResultRecord)
            p_c2 = rec_obj.predictions.copy()
            p_c2[0] = p_c2[0] + 1.23456789012345e-7
            p_b = rec_obj.predictions.copy()
            p_b[0] = p_b[0] + 1.11111111111111e-7
            expected_ctrl = float(abs(rec_obj.predictions[0] - p_c2[0]))
            expected_meas = float(abs(rec_obj.predictions[0] - p_b[0]))
            write_job_record(c1, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(
                c2, key, identity,
                ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=p_c2, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                ),
                loss, mps=False, gpu_uuid="uuid-0",
            )
            write_job_record(
                dir_b, key, identity,
                ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=p_b, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                ),
                loss, mps=False, gpu_uuid="uuid-0",
            )
            cli_ok = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli_ok.returncode, 0, cli_ok.stderr)
            self.assertIn(repr(expected_ctrl), cli_ok.stdout)
            self.assertIn(repr(expected_meas), cli_ok.stdout)

    def test_compare_tolerance_from_dyadic_equality_pooling_control_overflow_and_per_pair_lines(self) -> None:
        entries = _sample_record_pair()
        # 1. Dyadic positive equality (measured == 2 * ctrl_max > 0 exact in binary float64) -> PASS.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            key, identity, rec_obj, loss = entries[1]
            assert isinstance(rec_obj, ResultRecord)
            base_p = np.array([0.5, 0.5, 0.5], dtype=np.float64)
            ctrl_delta = 2.0**-20
            b_delta = 2.0**-19
            self.assertEqual(b_delta, 2.0 * ctrl_delta)

            def mk_fit(p0: float) -> ResultRecord:
                arr = base_p.copy()
                arr[0] = p0
                return ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=arr, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )

            write_job_record(c1, key, identity, mk_fit(0.5), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, mk_fit(0.5 + ctrl_delta), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, mk_fit(0.5 + b_delta), loss, mps=False, gpu_uuid="uuid-0")
            rep_dy = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertTrue(rep_dy.ok, rep_dy.mismatches)

        # 2. Pooling across jobs: control max comes from job 0, DIR_B diff needing it is in job 1 -> PASS.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            ckpt_key, ckpt_id, ckpt_obj, ckpt_loss = entries[0]
            fit_key, fit_id, fit_obj, fit_loss = entries[1]
            assert isinstance(ckpt_obj, tuple) and isinstance(fit_obj, ResultRecord)
            ctrl_delta = 2.0**-20
            b_delta = 2.0**-19

            c2_ckpt = tuple(
                ResultRecord(
                    cell=r.cell, config_id=r.config_id, seed=r.seed, folds=r.folds,
                    predictions=np.array([0.5 + ctrl_delta, 0.5, 0.5], dtype=np.float64),
                    labels=r.labels.copy(), mask=r.mask.copy(), complete=True,
                )
                for r in ckpt_obj
            )
            base_ckpt = tuple(
                ResultRecord(
                    cell=r.cell, config_id=r.config_id, seed=r.seed, folds=r.folds,
                    predictions=np.array([0.5, 0.5, 0.5], dtype=np.float64),
                    labels=r.labels.copy(), mask=r.mask.copy(), complete=True,
                )
                for r in ckpt_obj
            )
            base_fit = ResultRecord(
                cell=fit_obj.cell, config_id=fit_obj.config_id, seed=fit_obj.seed, folds=fit_obj.folds,
                predictions=np.array([0.5, 0.5, 0.5], dtype=np.float64),
                labels=fit_obj.labels.copy(), mask=fit_obj.mask.copy(), complete=True,
            )
            b_fit = ResultRecord(
                cell=fit_obj.cell, config_id=fit_obj.config_id, seed=fit_obj.seed, folds=fit_obj.folds,
                predictions=np.array([0.5 + b_delta, 0.5, 0.5], dtype=np.float64),
                labels=fit_obj.labels.copy(), mask=fit_obj.mask.copy(), complete=True,
            )
            write_job_record(c1, ckpt_key, ckpt_id, base_ckpt, ckpt_loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, ckpt_key, ckpt_id, c2_ckpt, ckpt_loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, ckpt_key, ckpt_id, base_ckpt, ckpt_loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c1, fit_key, fit_id, base_fit, fit_loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, fit_key, fit_id, base_fit, fit_loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, fit_key, fit_id, b_fit, fit_loss, mps=False, gpu_uuid="uuid-0")
            rep_pool = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertTrue(rep_pool.ok, rep_pool.mismatches)
            by_field = {row.field_path: row for row in rep_pool.field_tolerances}
            self.assertEqual(by_field["predictions"].control_key, ckpt_key)
            self.assertEqual(by_field["predictions"].measured_key, fit_key)

        # 3. Control-specific overflow: identical finite DIR_A/DIR_B, overflow ONLY inside control pair -> FAIL naming <control>.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a, dir_b, c1, c2 = root / "a", root / "b", root / "c1", root / "c2"
            key, identity, rec_obj, loss = entries[1]
            assert isinstance(rec_obj, ResultRecord)
            big = float(np.finfo(np.float64).max)

            def mk_val(v: float) -> ResultRecord:
                arr = rec_obj.predictions.copy()
                arr[0] = v
                return ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=arr, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )

            write_job_record(dir_a, key, identity, mk_val(0.0), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, mk_val(0.0), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c1, key, identity, mk_val(big), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, mk_val(-big / 4.0), loss, mps=False, gpu_uuid="uuid-0")
            rep_co = job_records.compare_record_dirs(dir_a, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_co.ok)
            self.assertTrue(any(k == "<control>" and "overflow" in msg.lower() for k, msg in rep_co.mismatches), rep_co.mismatches)

        # 4. Per-pair report lines: 3 distinct keys so each control[i] line carries THAT pair's own max and key.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, mps_dir = root / "c1", root / "c2", root / "c3", root / "mps"
            head = HeadSpec(3, 12)
            neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=3, weight_decay=0.1, rgat_layers=1)
            cell = Cell(horizon=1, supervision="forecast_all")
            loss = np.linspace(1.25, 0.5, 20, dtype=np.float64)
            labels = np.array([0.45, 0.55, 0.65], dtype=np.float64)
            mask = np.array([True, True, True], dtype=np.bool_)

            # Job 0: |c1-c2|=4*2^-20 (wins pair 1), |c1-c3|=0, |c2-c3|=4*2^-20 -> wait, make pair 3 win on job 2!
            # Use d = 2^-20:
            #   job 0: c1=0, c2=+6d, c3=0   -> |c1-c2|=6d, |c1-c3|=0,  |c2-c3|=6d
            #   job 1: c1=0, c2=0,   c3=+8d -> |c1-c2|=0,  |c1-c3|=8d, |c2-c3|=8d
            #   job 2: c1=0, c2=+5d, c3=-5d -> |c1-c2|=5d, |c1-c3|=5d, |c2-c3|=10d
            # Pair 1 (c1,c2) max = 6d on job 0; Pair 2 (c1,c3) max = 8d on job 1; Pair 3 (c2,c3) max = 10d on job 2!
            unit = 2.0**-20
            deltas = ((0.0, 6.0 * unit, 0.0), (0.0, 0.0, 8.0 * unit), (0.0, 5.0 * unit, -5.0 * unit))
            keys_by_seed: list[str] = []
            for seed, (dc1, dc2, dc3) in enumerate(deltas):
                job = ("fit", None, "cpu", cell, "V2B-D1-L03-H08-P00-F02-G30", seed, 0, head, neural, 0.2, 30)
                ident = job_identity(job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
                jkey = job_key(ident)
                keys_by_seed.append(jkey)
                for target_dir, delta, is_mps in (
                    (c1, dc1, False),
                    (c2, dc2, False),
                    (c3, dc3, False),
                    (mps_dir, 0.0, True),
                ):
                    rec = ResultRecord(
                        cell=cell, config_id="V2B-D1-L03-H08-P00-F02-G30", seed=seed, folds=(0,),
                        predictions=np.array([0.5 + delta, 0.5, 0.5], dtype=np.float64),
                        labels=labels.copy(), mask=mask.copy(), complete=True,
                    )
                    write_job_record(
                        target_dir, jkey, ident, rec, loss,
                        mps=is_mps, gpu_uuid="uuid-0",
                        mps_pipe="/run/p0" if is_mps else None, mps_pipe_live=is_mps,
                    )

            cli = self._run_cli(
                c1, mps_dir,
                "--tolerance-from", str(c1), str(c2),
                "--tolerance-from", str(c1), str(c3),
                "--tolerance-from", str(c2), str(c3),
                "--require-mps-differ",
            )
            self.assertEqual(cli.returncode, 0, cli.stderr)
            lines = cli.stdout.splitlines()
            l1 = next(ln for ln in lines if "control[1]" in ln)
            l2 = next(ln for ln in lines if "control[2]" in ln)
            l3 = next(ln for ln in lines if "control[3]" in ln)
            self.assertIn(f"predictions={6.0 * unit!r} (key={keys_by_seed[0]})", l1)
            self.assertIn(f"predictions={8.0 * unit!r} (key={keys_by_seed[1]})", l2)
            self.assertIn(f"predictions={10.0 * unit!r} (key={keys_by_seed[2]})", l3)

    def test_compare_tolerance_from_rejects_subnormal_exceeding_2x_bound(self) -> None:
        # Codex subnormal case: control max = 1e-323 -> 2x bound = 2e-323; measured 2.5e-323 exceeds 2e-323
        # (whereas 2.5e-323 / 2 rounds to 1e-323 in IEEE-754 subnormals and would falsely pass under division).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)

            def mk_sub(p0: float) -> ResultRecord:
                arr = np.array([p0, 0.5, 0.5], dtype=np.float64)
                return ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=arr, labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )

            write_job_record(c1, key, identity, mk_sub(0.0), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, mk_sub(1.0e-323), loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, mk_sub(2.5e-323), loss, mps=False, gpu_uuid="uuid-0")

            rep = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep.ok)
            self.assertTrue(any(k == key for k, _ in rep.mismatches), rep.mismatches)
            cli = self._run_cli(c1, dir_b, "--tolerance-from", str(c1), str(c2))
            self.assertEqual(cli.returncode, 1)
            self.assertNotIn("[PASS]", cli.stderr)

    def test_compare_tolerance_from_uses_filesystem_dir_identity_for_triangle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, c3, mps_dir = root / "c1", root / "c2", root / "c3", root / "mps"
            key, identity, rec_obj, loss = _sample_record_pair()[1]
            assert isinstance(rec_obj, ResultRecord)
            for d in (c1, c2, c3):
                write_job_record(d, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(
                mps_dir, key, identity, rec_obj, loss,
                mps=True, gpu_uuid="uuid-0", mps_pipe="/run/p0", mps_pipe_live=True,
            )

            # 1. Symlink spelling of DIR_A in controls vs direct DIR_A on CLI -> triangle accepted.
            c1_link = root / "c1-link"
            c1_link.symlink_to(c1)
            rep_sym_ok = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=((c1_link, c2), (c1_link, c3), (c2, c3)), require_mps_differ=True,
            )
            self.assertTrue(rep_sym_ok.ok, rep_sym_ok.mismatches)

            # 2. Two spellings of one dir (via symlink) count as one dir in the triangle -> FAIL.
            rep_sym_dup = job_records.compare_record_dirs(
                c1, mps_dir, tolerance_from=((c1, c1_link), (c1, c2), (c1_link, c2)), require_mps_differ=True,
            )
            self.assertFalse(rep_sym_dup.ok)
            self.assertTrue(any(k == "<control>" for k, _ in rep_sym_dup.mismatches))

            # 3. Distinct resolved path strings sharing the same (st_dev, st_ino) — e.g. case-insensitive FS
            #    (src/SRC/Src) or bind mount — must be recognized as the same filesystem object.
            c1_upper = root / "C1"
            if c1_upper.is_dir() and c1_upper.stat().st_ino == c1.stat().st_ino:
                # Real case-insensitive filesystem check (macOS APFS).
                rep_case_dup = job_records.compare_record_dirs(
                    c1, mps_dir,
                    tolerance_from=((c1, c1_upper), (c1, c2), (c1_upper, c2)),
                    require_mps_differ=True,
                )
                self.assertFalse(rep_case_dup.ok)
                rep_case_ok = job_records.compare_record_dirs(
                    c1, mps_dir,
                    tolerance_from=((c1_upper, c2), (c1_upper, c3), (c2, c3)),
                    require_mps_differ=True,
                )
                self.assertTrue(rep_case_ok.ok, rep_case_ok.mismatches)

            # Platform-independent (st_dev, st_ino) check (works on case-sensitive Linux too):
            # distinct path `c1_alias` whose os.stat reports the same (st_dev, st_ino) as `c1`.
            c1_alias = root / "c1-bind-alias"
            write_job_record(c1_alias, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
            orig_stat = Path.stat
            c1_stat = orig_stat(c1)

            def fake_stat(self_path: Path, *args: object, **kwargs: object) -> os.stat_result:
                if self_path == c1_alias:
                    return c1_stat
                return orig_stat(self_path, *args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(Path, "stat", fake_stat):
                rep_alias_dup = job_records.compare_record_dirs(
                    c1, mps_dir,
                    tolerance_from=((c1, c1_alias), (c1, c2), (c1_alias, c2)),
                    require_mps_differ=True,
                )
                self.assertFalse(rep_alias_dup.ok)
                rep_alias_ok = job_records.compare_record_dirs(
                    c1, mps_dir,
                    tolerance_from=((c1_alias, c2), (c1_alias, c3), (c2, c3)),
                    require_mps_differ=True,
                )
                self.assertTrue(rep_alias_ok.ok, rep_alias_ok.mismatches)

            # 4. Same st_ino on different st_dev must be treated as distinct directories.
            c2_same_ino = os.stat_result((
                c1_stat.st_mode, c1_stat.st_ino, c1_stat.st_dev + 1,
                c1_stat.st_nlink, c1_stat.st_uid, c1_stat.st_gid,
                c1_stat.st_size, c1_stat.st_atime, c1_stat.st_mtime, c1_stat.st_ctime,
            ))
            c3_same_ino = os.stat_result((
                c1_stat.st_mode, c1_stat.st_ino, c1_stat.st_dev + 2,
                c1_stat.st_nlink, c1_stat.st_uid, c1_stat.st_gid,
                c1_stat.st_size, c1_stat.st_atime, c1_stat.st_mtime, c1_stat.st_ctime,
            ))

            def fake_stat_diff_dev(self_path: Path, *args: object, **kwargs: object) -> os.stat_result:
                if self_path == c2:
                    return c2_same_ino
                if self_path == c3:
                    return c3_same_ino
                return orig_stat(self_path, *args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(Path, "stat", fake_stat_diff_dev):
                rep_diff_dev_exact = job_records.compare_record_dirs(c1, c2)
                self.assertTrue(rep_diff_dev_exact.ok, rep_diff_dev_exact.mismatches)
                rep_diff_dev_tri = job_records.compare_record_dirs(
                    c1, mps_dir,
                    tolerance_from=((c1, c2), (c1, c3), (c2, c3)),
                    require_mps_differ=True,
                )
                self.assertTrue(rep_diff_dev_tri.ok, rep_diff_dev_tri.mismatches)

    def test_compare_fails_when_side_a_manifest_vanishes_after_existence_check(self) -> None:
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        orig_is_file = Path.is_file
        for mode in ("exact", "tolerance"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dir_a, dir_b, ctrl_c = root / "a", root / "b", root / "c"
                for d in (dir_a, dir_b, ctrl_c):
                    write_job_record(d, key, identity, rec_obj, loss, mps=False, gpu_uuid="uuid-0")
                manifest_a = dir_a / job_records.SENTINEL_MANIFEST_FILENAME
                manifest_b = dir_b / job_records.SENTINEL_MANIFEST_FILENAME
                manifest_body = json.dumps({"schema": "sentinel_manifest_v1", "expected_keys": [key]})
                manifest_a.write_text(manifest_body, encoding="utf-8")
                manifest_b.write_text(manifest_body, encoding="utf-8")

                unlinked = [False]

                def racing_is_file(
                    self_path: Path,
                    _target: Path = manifest_a,
                    _unlinked: list[bool] = unlinked,
                ) -> bool:
                    exists = bool(orig_is_file(self_path))
                    if self_path == _target and exists and not _unlinked[0]:
                        _unlinked[0] = True
                        self_path.unlink()
                        return True
                    return exists

                argv = ["compare", str(dir_a), str(dir_b)]
                if mode == "tolerance":
                    argv.extend(["--tolerance-from", str(dir_a), str(ctrl_c)])
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(Path, "is_file", racing_is_file),
                    contextlib.redirect_stdout(out_buf),
                    contextlib.redirect_stderr(err_buf),
                ):
                    rc = job_records.main(argv)
                self.assertEqual(rc, 1, f"expected exit 1, stdout={out_buf.getvalue()!r} stderr={err_buf.getvalue()!r}")
                self.assertIn("<expect>", err_buf.getvalue())
                self.assertIn("dir_a", err_buf.getvalue())

    def test_compare_tolerance_from_accepts_identical_non_native_endian_float64_and_float32(self) -> None:
        key, identity, rec_obj, loss = _sample_record_pair()[1]
        assert isinstance(rec_obj, ResultRecord)
        for dt in (np.dtype(">f8"), np.dtype(">f4")):
            with self.subTest(dtype=str(dt)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                c1, c2, dir_b = root / "c1", root / "c2", root / "b"
                be_rec = ResultRecord(
                    cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                    predictions=rec_obj.predictions.astype(dt),  # type: ignore[arg-type]
                    labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
                )
                for d in (c1, c2, dir_b):
                    write_job_record(d, key, identity, be_rec, loss, mps=False, gpu_uuid="uuid-0")
                rep = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
                self.assertTrue(rep.ok, rep.mismatches)

        # Mixed endianness (>f8 vs <f8) still fails exact dtype check.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1, c2, dir_b = root / "c1", root / "c2", root / "b"
            be_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                predictions=rec_obj.predictions.astype(np.dtype(">f8")),  # type: ignore[arg-type]
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
            )
            le_rec = ResultRecord(
                cell=rec_obj.cell, config_id=rec_obj.config_id, seed=rec_obj.seed, folds=rec_obj.folds,
                predictions=rec_obj.predictions.astype(np.dtype("<f8")),  # type: ignore[arg-type]
                labels=rec_obj.labels.copy(), mask=rec_obj.mask.copy(), complete=True,
            )
            write_job_record(c1, key, identity, be_rec, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(c2, key, identity, be_rec, loss, mps=False, gpu_uuid="uuid-0")
            write_job_record(dir_b, key, identity, le_rec, loss, mps=False, gpu_uuid="uuid-0")
            rep_mixed = job_records.compare_record_dirs(c1, dir_b, tolerance_from=((c1, c2),))
            self.assertFalse(rep_mixed.ok)
            self.assertTrue(any("dtype" in msg.lower() for _, msg in rep_mixed.mismatches))


if __name__ == "__main__":
    unittest.main()
