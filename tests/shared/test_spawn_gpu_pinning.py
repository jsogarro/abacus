"""Tests for spawned-worker GPU pinning, MPS pipe checks, and one-time shared provider shipping (T5)."""
from __future__ import annotations

import functools
import io
import json
import os
import pickle
import queue
import subprocess
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest import mock

import torch
from _spawn_probe import run_pool_script
from abacus_core.model import walkforward
from abacus_core.tuning.v2_launch import _run_v2_job

_run_pool_script = functools.partial(run_pool_script, timeout=120, deterministic=True)


class SharedProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = (
            torch.are_deterministic_algorithms_enabled(),
            torch.get_num_threads(),
        )
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        walkforward._init_error = None
        if hasattr(walkforward, "_worker_shared") and hasattr(walkforward, "_NO_SHARED"):
            walkforward._worker_shared = walkforward._NO_SHARED
        torch.use_deterministic_algorithms(self._previous[0])
        torch.set_num_threads(self._previous[1])

    def test_map_spawned_ships_shared_object_once_to_worker_global(self) -> None:
        done = _run_pool_script("""
shared = {"tag": "once", "values": [1, 2, 3]}
rows = list(walkforward._map_spawned(probe.read_shared, [10, 20, 30, 40], 2, shared=shared))
print(json.dumps(rows))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        rows = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(
            rows,
            [[{"tag": "once", "values": [1, 2, 3]}, item] for item in (10, 20, 30, 40)],
        )

    def test_dispatch_with_shared_provider_is_bit_equal_to_serial_per_job_provider(self) -> None:
        done = _run_pool_script("""
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.search import ResultRecord
from abacus_core.tuning.v2_launch import _dispatch, _run_v2_job

provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
jobs = [
    ("checkpoints", provider, "cpu", cell, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (20,)),
    ("checkpoints", provider, "cpu", cell, "V2A-D1-R003-W01", 1, 0, head, neural, 0.0, 30, (20,)),
    ("fit", provider, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", 0, 1, head, neural, 0.0, 30),
    ("fit", provider, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", 1, 1, head, neural, 0.0, 30),
]

def encode(results):
    flat = []
    for item in results:
        rows = (item,) if isinstance(item, ResultRecord) else item
        for rec in rows:
            flat.append([
                rec.cell.horizon,
                rec.cell.supervision,
                rec.config_id,
                rec.seed,
                list(rec.folds),
                rec.complete,
                rec.predictions.tobytes().hex(),
                rec.labels.tobytes().hex(),
                rec.mask.tobytes().hex(),
            ])
    return flat

serial = encode([_run_v2_job(job) for job in jobs])
spawned = encode(_dispatch(jobs, workers=2))
print(json.dumps({"serial": serial, "spawned": spawned}))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(len(out["spawned"]), 4)
        self.assertEqual(out["spawned"], out["serial"])

    def test_pickled_job_does_not_contain_provider(self) -> None:
        done = _run_pool_script("""
from concurrent.futures import ProcessPoolExecutor
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.v2_launch import _dispatch

provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
provider_bytes = pickle.dumps(provider)
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
jobs = [
    ("checkpoints", provider, "cpu", cell, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (20,)),
    ("checkpoints", provider, "cpu", cell, "V2A-D1-R003-W01", 1, 0, head, neural, 0.0, 30, (20,)),
    ("fit", provider, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", 0, 1, head, neural, 0.0, 30),
    ("fit", provider, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", 1, 1, head, neural, 0.0, 30),
]

submitted = []
shared_seen = []
provider_pickles = [0]
real_submit = ProcessPoolExecutor.submit
real_map = walkforward._map_spawned
real_dumps = walkforward.pickle.dumps

def spy_submit(pool, fn, *args):
    submitted.append(args[-1])
    return real_submit(pool, fn, *args)

def spy_map(fn, items, workers, **kwargs):
    shared_seen.append(kwargs.get("shared") is provider)
    return real_map(fn, items, workers, **kwargs)

def spy_dumps(obj, *args, **kwargs):
    if obj is provider:
        provider_pickles[0] += 1
    return real_dumps(obj, *args, **kwargs)

ProcessPoolExecutor.submit = spy_submit
walkforward._map_spawned = spy_map
walkforward.pickle.dumps = spy_dumps
try:
    _dispatch(jobs, workers=2)
finally:
    ProcessPoolExecutor.submit = real_submit
    walkforward._map_spawned = real_map
    walkforward.pickle.dumps = real_dumps

print(json.dumps({
    "shared_seen": shared_seen,
    "provider_pickles": provider_pickles[0],
    "payload_count": len(submitted),
    "all_bytes": all(isinstance(p, bytes) for p in submitted),
    "any_provider_name": any(b"SyntheticProvider" in p or b"RealDataProvider" in p for p in submitted),
    "any_slot1_provider": any(isinstance(pickle.loads(p)[1], SyntheticProvider) for p in submitted),
    "max_payload_len": max(len(p) for p in submitted),
    "provider_bytes_len": len(provider_bytes),
}))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["shared_seen"], [True])
        self.assertEqual(out["provider_pickles"], 1)
        self.assertEqual(out["payload_count"], 4)
        self.assertTrue(out["all_bytes"])
        self.assertFalse(out["any_provider_name"])
        self.assertFalse(out["any_slot1_provider"])
        self.assertLess(out["max_payload_len"], out["provider_bytes_len"] // 10)

    def test_run_v2_job_resolves_shared_provider_for_pilot_checkpoints_and_fit(self) -> None:
        from abacus_core.tuning import v2_launch

        sentinel_provider = object()
        placeholder = v2_launch._SHARED_PROVIDER
        walkforward._worker_shared = sentinel_provider

        with mock.patch.object(v2_launch, "_pilot_seconds", return_value=1.25) as pilot:
            self.assertEqual(_run_v2_job(("pilot", placeholder, "cpu", "reg", 20)), 1.25)
        self.assertIs(pilot.call_args.args[0], sentinel_provider)

        runner_instance = mock.MagicMock()
        runner_instance.run_checkpoints.return_value = ("ckpt",)
        runner_instance.run_spec.return_value = "fit-rec"
        with mock.patch.object(v2_launch, "ProviderStagedRunner", return_value=runner_instance) as runner_cls:
            self.assertEqual(
                _run_v2_job(("checkpoints", placeholder, "cpu", "cell", "base", 0, 0, "h", "n", 0.0, 30, (20,))),
                ("ckpt",),
            )
            self.assertIs(runner_cls.call_args.kwargs["provider"], sentinel_provider)
            self.assertEqual(
                _run_v2_job(("fit", placeholder, "cpu", "cell", "cfg", 0, 0, "h", "n", 0.0, 30)),
                "fit-rec",
            )
            self.assertIs(runner_cls.call_args.kwargs["provider"], sentinel_provider)

    def test_run_v2_job_with_losses_resolves_shared_provider(self) -> None:
        import numpy as np
        from abacus_core.tuning import v2_launch

        sentinel_provider = object()
        placeholder = v2_launch._SHARED_PROVIDER
        walkforward._worker_shared = sentinel_provider
        losses = np.array([1.0, 0.5], dtype=np.float64)

        runner_instance = mock.MagicMock()
        runner_instance.run_checkpoints.return_value = (("ckpt",), losses)
        runner_instance.run_spec.return_value = ("fit-rec", losses)
        with mock.patch.object(v2_launch, "ProviderStagedRunner", return_value=runner_instance) as runner_cls:
            res_ckpt, loss_ckpt = v2_launch._run_v2_job_with_losses(
                ("checkpoints", placeholder, "cpu", "cell", "base", 0, 0, "h", "n", 0.0, 30, (20,)),
            )
            self.assertEqual(res_ckpt, ("ckpt",))
            self.assertEqual(loss_ckpt.tobytes(), losses.tobytes())
            self.assertIs(runner_cls.call_args.kwargs["provider"], sentinel_provider)

            res_fit, loss_fit = v2_launch._run_v2_job_with_losses(
                ("fit", placeholder, "cpu", "cell", "cfg", 0, 0, "h", "n", 0.0, 30),
            )
            self.assertEqual(res_fit, "fit-rec")
            self.assertEqual(loss_fit.tobytes(), losses.tobytes())
            self.assertIs(runner_cls.call_args.kwargs["provider"], sentinel_provider)

    def test_recorded_dispatch_pickles_provider_once_and_matches_serial_records(self) -> None:
        done = _run_pool_script("""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.job_records import (
    JobRecordStore,
    device_class_string,
    read_job_record,
)
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.search import ResultRecord
from abacus_core.tuning.v2_launch import _dispatch

provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
provider_bytes = pickle.dumps(provider)
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
jobs = [
    ("checkpoints", provider, "cpu", cell, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (20,)),
    ("checkpoints", provider, "cpu", cell, "V2A-D1-R003-W01", 1, 0, head, neural, 0.0, 30, (20,)),
    ("fit", provider, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", 0, 1, head, neural, 0.0, 30),
    ("fit", provider, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", 1, 1, head, neural, 0.0, 30),
]

def encode(results):
    flat = []
    for item in results:
        rows = (item,) if isinstance(item, ResultRecord) else item
        for rec in rows:
            flat.append([
                rec.cell.horizon,
                rec.cell.supervision,
                rec.config_id,
                rec.seed,
                list(rec.folds),
                rec.complete,
                rec.predictions.tobytes().hex(),
                rec.labels.tobytes().hex(),
                rec.mask.tobytes().hex(),
            ])
    return flat

dcls = device_class_string("cpu")
with tempfile.TemporaryDirectory() as serial_tmp, tempfile.TemporaryDirectory() as spawned_tmp:
    serial_store = JobRecordStore(serial_tmp, bundle_digest="a" * 64, code_digest="b" * 64, device_class=dcls)
    spawned_store = JobRecordStore(spawned_tmp, bundle_digest="a" * 64, code_digest="b" * 64, device_class=dcls)

    serial_results = _dispatch(jobs, workers=1, record_store=serial_store)

    submitted = []
    shared_seen = []
    provider_pickles = [0]
    real_submit = ProcessPoolExecutor.submit
    real_map = walkforward._map_spawned
    real_dumps = walkforward.pickle.dumps

    def spy_submit(pool, fn, *args):
        submitted.append(args[-1])
        return real_submit(pool, fn, *args)

    def spy_map(fn, items, workers, **kwargs):
        shared_seen.append(kwargs.get("shared") is provider)
        return real_map(fn, items, workers, **kwargs)

    def spy_dumps(obj, *args, **kwargs):
        if obj is provider:
            provider_pickles[0] += 1
        return real_dumps(obj, *args, **kwargs)

    ProcessPoolExecutor.submit = spy_submit
    walkforward._map_spawned = spy_map
    walkforward.pickle.dumps = spy_dumps
    try:
        spawned_results = _dispatch(jobs, workers=2, record_store=spawned_store)
    finally:
        ProcessPoolExecutor.submit = real_submit
        walkforward._map_spawned = real_map
        walkforward.pickle.dumps = real_dumps

    serial_keys = sorted(p.stem for p in Path(serial_tmp).glob("*.pkl"))
    spawned_keys = sorted(p.stem for p in Path(spawned_tmp).glob("*.pkl"))
    serial_records = {
        k: (r.identity, encode([r.result]), r.train_loss.tobytes().hex())
        for k in serial_keys
        for r in (read_job_record(Path(serial_tmp) / f"{k}.pkl", expected_key=k),)
    }
    spawned_records = {
        k: (r.identity, encode([r.result]), r.train_loss.tobytes().hex())
        for k in spawned_keys
        for r in (read_job_record(Path(spawned_tmp) / f"{k}.pkl", expected_key=k),)
    }

print(json.dumps({
    "shared_seen": shared_seen,
    "provider_pickles": provider_pickles[0],
    "payload_count": len(submitted),
    "all_bytes": all(isinstance(p, bytes) for p in submitted),
    "any_provider_name": any(b"SyntheticProvider" in p or b"RealDataProvider" in p for p in submitted),
    "any_slot1_provider": any(isinstance(pickle.loads(p)[1], SyntheticProvider) for p in submitted),
    "max_payload_len": max(len(p) for p in submitted),
    "provider_bytes_len": len(provider_bytes),
    "results_equal": encode(spawned_results) == encode(serial_results),
    "keys_equal": spawned_keys == serial_keys and len(spawned_keys) == 4,
    "records_equal": spawned_records == serial_records,
}))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["shared_seen"], [True])
        self.assertEqual(out["provider_pickles"], 1)
        self.assertEqual(out["payload_count"], 4)
        self.assertTrue(out["all_bytes"])
        self.assertFalse(out["any_provider_name"])
        self.assertFalse(out["any_slot1_provider"])
        self.assertLess(out["max_payload_len"], out["provider_bytes_len"] // 10)
        self.assertTrue(out["results_equal"])
        self.assertTrue(out["keys_equal"])
        self.assertTrue(out["records_equal"])


class WorkerGpuPinningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = (
            torch.are_deterministic_algorithms_enabled(),
            torch.get_num_threads(),
        )
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        walkforward._init_error = None
        walkforward._worker_gpu_id = None
        walkforward._worker_gpu_uuid = None
        if hasattr(walkforward, "_worker_shared") and hasattr(walkforward, "_NO_SHARED"):
            walkforward._worker_shared = walkforward._NO_SHARED
        torch.use_deterministic_algorithms(self._previous[0])
        torch.set_num_threads(self._previous[1])

    def test_unset_env_preserves_existing_environment_and_logs_no_uuid(self) -> None:
        done = _run_pool_script(
            """
rows = list(walkforward._map_spawned(probe.gpu_env, [0.0, 0.0], 2))
print(json.dumps(rows))
""",
            env={"CUDA_VISIBLE_DEVICES": "7"},
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        rows = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual([(r[1], r[2]) for r in rows], [("7", None), ("7", None)])
        self.assertNotIn("uuid", done.stderr)

    def test_worker_gpus_round_robin_and_mps_pipe_across_gpu_counts_and_non_multiples(self) -> None:
        cases: tuple[tuple[str, str, str | None, int, list[str]], ...] = (
            ("2_gpus_4_workers_with_mps", "2,5", "/tmp/nvidia-mps-", 4, ["2", "2", "5", "5"]),  # noqa: S108  # literal /tmp fixture path, never opened
            ("2_gpus_3_workers_without_mps", "1,3", None, 3, ["1", "1", "3"]),
            ("1_gpu_3_workers", "0", "/tmp/nvidia-mps-", 3, ["0", "0", "0"]),  # noqa: S108  # literal /tmp fixture path, never opened
            ("4_gpus_6_workers", "0,1,2,3", "/tmp/nvidia-mps-", 6, ["0", "0", "1", "1", "2", "3"]),  # noqa: S108  # literal /tmp fixture path, never opened
            ("8_gpus_10_workers", "0,1,2,3,4,5,6,7", "/tmp/nvidia-mps-", 10, ["0", "0", "1", "1", "2", "3", "4", "5", "6", "7"]),  # noqa: S108  # literal /tmp fixture path, never opened
        )
        for label, gpus, mps_prefix, workers, expected_ids in cases:
            with self.subTest(case=label):
                env: dict[str, str | None] = {"ABACUS_WORKER_GPUS": gpus}
                if mps_prefix is not None:
                    env["ABACUS_MPS_PIPE_PREFIX"] = mps_prefix
                done = _run_pool_script(
                    f"""
with tempfile.TemporaryDirectory() as barrier:
    rows = list(walkforward._map_spawned(probe.gpu_env_barrier, [(barrier, {workers})] * {workers}, {workers}))
print(json.dumps(rows))
""",
                    env=env,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                rows = json.loads(done.stdout.strip().splitlines()[-1])
                self.assertEqual(len({row[0] for row in rows}), workers)
                if mps_prefix is not None:
                    # Under per-GPU MPS daemons, each daemon exposes only ordinal 0 to its clients.
                    self.assertEqual([row[1] for row in rows], ["0"] * workers)
                    self.assertEqual(
                        sorted(row[2] for row in rows),
                        sorted(f"{mps_prefix}{gpu_id}" for gpu_id in expected_ids),
                    )
                else:
                    self.assertEqual(sorted(row[1] for row in rows), expected_ids)
                    self.assertTrue(all(row[2] is None for row in rows))

    def test_env_set_before_first_torch_cuda_call_and_uuid_logged_once(self) -> None:
        # Without MPS: GPU '3' pins CUDA_VISIBLE_DEVICES='3', pipe unset, CUDA_DEVICE_ORDER='PCI_BUS_ID'.
        events: list[tuple[str, str | None, str | None, str | None]] = []

        def fake_is_available() -> bool:
            events.append((
                "is_available",
                os.environ.get("CUDA_VISIBLE_DEVICES"),
                os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
                os.environ.get("CUDA_DEVICE_ORDER"),
            ))
            return True

        def fake_get_device_properties(device: int) -> SimpleNamespace:
            events.append((
                f"get_device_properties({device})",
                os.environ.get("CUDA_VISIBLE_DEVICES"),
                os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
                os.environ.get("CUDA_DEVICE_ORDER"),
            ))
            return SimpleNamespace(uuid="11111111-2222-3333-4444-555555555555")

        gpu_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        gpu_queue.put("3")
        settings = walkforward._worker_settings()
        stderr_buf = io.StringIO()

        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch.object(walkforward, "_exit_with_parent", return_value=None), \
                mock.patch.object(torch.cuda, "is_initialized", return_value=False), \
                mock.patch.object(torch.cuda, "is_available", side_effect=fake_is_available), \
                mock.patch.object(torch.cuda, "get_device_properties", side_effect=fake_get_device_properties), \
                redirect_stderr(stderr_buf):
            walkforward._start_spawned_worker(
                settings,
                os.getpid(),
                gpu_queue,  # type: ignore[arg-type]
                None,
                None,
            )
            self.assertIsNone(walkforward._init_error)
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "3")
            self.assertIsNone(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
            self.assertEqual(os.environ.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
            self.assertEqual(
                walkforward._worker_gpu_metadata("cuda"),
                (3, "GPU-11111111-2222-3333-4444-555555555555"),
            )
            # Running multiple tasks on the initialised worker must not log the UUID again.
            walkforward._unwrap(walkforward._call_spawned(lambda x: x, pickle.dumps(1)))
            walkforward._unwrap(walkforward._call_spawned(lambda x: x, pickle.dumps(2)))

        self.assertGreaterEqual(len(events), 2)
        for name, visible, pipe, order in events:
            with self.subTest(call=name):
                self.assertEqual(visible, "3")
                self.assertIsNone(pipe)
                self.assertEqual(order, "PCI_BUS_ID")
        self.assertEqual([e[0] for e in events].count("get_device_properties(0)"), 1)
        expected_line = f"worker {os.getpid()} gpu 3 uuid GPU-11111111-2222-3333-4444-555555555555"
        self.assertEqual(stderr_buf.getvalue().splitlines(), [expected_line])

    def test_mps_prefix_pins_visible_device_zero_and_reports_physical_gpu_metadata(self) -> None:
        # With MPS prefix: GPU '3' must set CUDA_VISIBLE_DEVICES='0', pipe '/tmp/nvidia-mps-3',
        # CUDA_DEVICE_ORDER='PCI_BUS_ID'; take actual UUID from torch.cuda.get_device_properties(0).uuid,
        # cross-check against nvidia-smi -i 3 after normalizing, and store the nvidia-smi form.
        events: list[tuple[str | None, str | None, str | None]] = []

        def fake_is_available() -> bool:
            events.append((
                os.environ.get("CUDA_VISIBLE_DEVICES"),
                os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
                os.environ.get("CUDA_DEVICE_ORDER"),
            ))
            return True

        fake_smi = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="GPU-phys-3333-uuid\n", stderr="",
        )
        gpu_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        gpu_queue.put("3")
        settings = walkforward._worker_settings()
        stderr_buf = io.StringIO()
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
        }
        # Match case (different casing and GPU- prefix normalize equal; nvidia-smi form is stored).
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch.object(walkforward, "_exit_with_parent", return_value=None), \
                mock.patch.object(torch.cuda, "is_initialized", return_value=False), \
                mock.patch.object(torch.cuda, "is_available", side_effect=fake_is_available), \
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(uuid=" GPU-PHYS-3333-UUID "),
                ), \
                mock.patch.object(walkforward.subprocess, "run", return_value=fake_smi) as smi_run, \
                redirect_stderr(stderr_buf):
            walkforward._start_spawned_worker(
                settings,
                os.getpid(),
                gpu_queue,  # type: ignore[arg-type]
                "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
                None,
            )
            self.assertIsNone(walkforward._init_error)
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "0")
            self.assertEqual(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"), "/tmp/nvidia-mps-3")  # noqa: S108  # literal /tmp fixture path, never opened
            self.assertEqual(os.environ.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
            self.assertEqual(walkforward._worker_gpu_metadata("cuda"), (3, "GPU-phys-3333-uuid"))
            # Uncached _worker_gpu_metadata also cross-checks and returns the canonical GPU-<lower> form.
            walkforward._worker_gpu_uuid = None
            self.assertEqual(walkforward._worker_gpu_metadata("cuda"), (3, "GPU-phys-3333-uuid"))
            # Fallback when torch gives no UUID still uses nvidia-smi -i 3 in canonical form.
            walkforward._worker_gpu_uuid = None
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(uuid=None)):
                self.assertEqual(walkforward._worker_gpu_metadata("cuda"), (3, "GPU-phys-3333-uuid"))

        self.assertEqual(events[0], ("0", "/tmp/nvidia-mps-3", "PCI_BUS_ID"))  # noqa: S108  # literal /tmp fixture path, never opened
        self.assertGreaterEqual(smi_run.call_count, 3)
        for call in smi_run.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd[:3], ["nvidia-smi", "-i", "3"])
        expected_line = f"worker {os.getpid()} gpu 3 uuid GPU-phys-3333-uuid"
        self.assertEqual(stderr_buf.getvalue().splitlines(), [expected_line])

    def test_mps_uuid_mismatch_between_torch_and_nvidia_smi_raises_worker_setup_error(self) -> None:
        fake_smi = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="GPU-3333-expected-uuid\n", stderr="",
        )
        gpu_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        gpu_queue.put("3")
        settings = walkforward._worker_settings()
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
        }
        expected_msg = "worker on GPU 3 reports UUID 0000-actual-uuid, expected 3333-expected-uuid"
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch.object(walkforward, "_exit_with_parent", return_value=None), \
                mock.patch.object(torch.cuda, "is_initialized", return_value=False), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(uuid="GPU-0000-ACTUAL-UUID"),
                ), \
                mock.patch.object(walkforward.subprocess, "run", return_value=fake_smi):
            walkforward._start_spawned_worker(
                settings,
                os.getpid(),
                gpu_queue,  # type: ignore[arg-type]
                "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
                None,
            )
            self.assertEqual(walkforward._init_error, expected_msg)
            with self.assertRaisesRegex(walkforward.WorkerSetupError, expected_msg):
                walkforward._unwrap(walkforward._call_spawned(lambda x: x, pickle.dumps(1)))
            # Direct _worker_gpu_metadata call must also raise WorkerSetupError on mismatch.
            walkforward._worker_gpu_uuid = None
            with self.assertRaisesRegex(walkforward.WorkerSetupError, expected_msg):
                walkforward._worker_gpu_metadata("cuda")

    def test_already_initialised_cuda_is_refused(self) -> None:
        gpu_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        gpu_queue.put("0")
        settings = walkforward._worker_settings()
        with mock.patch.object(walkforward, "_exit_with_parent", return_value=None), \
                mock.patch.object(torch.cuda, "is_initialized", return_value=True):
            walkforward._start_spawned_worker(
                settings,
                os.getpid(),
                gpu_queue,  # type: ignore[arg-type]
                None,
                None,
            )
        self.assertIsNotNone(walkforward._init_error)
        self.assertIn("initialis", (walkforward._init_error or "").lower())
        with self.assertRaisesRegex(walkforward.WorkerSetupError, "initialis"):
            walkforward._unwrap(walkforward._call_spawned(lambda x: x, pickle.dumps(1)))

    def test_mismatched_pipe_dir_refuses_to_start(self) -> None:
        cases = (
            (
                "preset_pipe_disagrees_with_prefix",
                {
                    "ABACUS_WORKER_GPUS": "0",
                    "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
                    "CUDA_MPS_PIPE_DIRECTORY": "/tmp/nvidia-mps-1",  # noqa: S108  # literal /tmp fixture path, never opened
                },
                1,
                [0.0],
                r"raised WorkerSetupError CUDA_MPS_PIPE_DIRECTORY='/tmp/nvidia-mps-1' does not match GPU id '0' \(expected '/tmp/nvidia-mps-0'\)",
            ),
            (
                "preset_pipe_disagrees_without_prefix",
                {
                    "ABACUS_WORKER_GPUS": "0",
                    "CUDA_MPS_PIPE_DIRECTORY": "/tmp/nvidia-mps-1",  # noqa: S108  # literal /tmp fixture path, never opened
                },
                1,
                [0.0],
                r"raised WorkerSetupError CUDA_MPS_PIPE_DIRECTORY='/tmp/nvidia-mps-1' does not match GPU id '0'",
            ),
            (
                "prefix_ending_in_digit_produces_wrong_id",
                {
                    "ABACUS_WORKER_GPUS": "0",
                    "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-1",  # noqa: S108  # literal /tmp fixture path, never opened
                },
                1,
                [0.0],
                r"raised WorkerSetupError MPS pipe directory '/tmp/nvidia-mps-10' does not match GPU id '0'",
            ),
            (
                "preset_pipe_without_numeric_suffix",
                {
                    "ABACUS_WORKER_GPUS": "0",
                    "CUDA_MPS_PIPE_DIRECTORY": "/tmp/nvidia-mps",  # noqa: S108  # literal /tmp fixture path, never opened
                },
                1,
                [0.0],
                r"raised WorkerSetupError CUDA_MPS_PIPE_DIRECTORY='/tmp/nvidia-mps' does not match GPU id '0'",
            ),
            (
                "second_worker_mismatches_single_preset_pipe",
                {
                    "ABACUS_WORKER_GPUS": "0,1",
                    "CUDA_MPS_PIPE_DIRECTORY": "/tmp/nvidia-mps-0",  # noqa: S108  # literal /tmp fixture path, never opened
                },
                2,
                [0.3, 0.3],
                r"raised WorkerSetupError CUDA_MPS_PIPE_DIRECTORY='/tmp/nvidia-mps-0' does not match GPU id '1'",
            ),
        )
        for label, env, workers, items, expected_pattern in cases:
            with self.subTest(case=label):
                done = _run_pool_script(
                    f"""
try:
    list(walkforward._map_spawned(probe.gpu_env, {items!r}, {workers}))
except Exception as error:
    print("raised", type(error).__name__, error)
""",
                    env=env,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertRegex(done.stdout, expected_pattern)

    def test_invalid_gpu_env_is_refused_before_spawning(self) -> None:
        for label, env in (
            ("non_digit", {"ABACUS_WORKER_GPUS": "0,abc"}),
            ("empty_entry", {"ABACUS_WORKER_GPUS": "0,,1"}),
            ("mps_prefix_without_gpus", {"ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"}),  # noqa: S108  # literal /tmp fixture path, never opened
        ):
            with self.subTest(case=label):
                done = _run_pool_script(
                    """
try:
    list(walkforward._map_spawned(probe.gpu_env, [0.0], 1))
except ValueError as error:
    print("raised ValueError", error)
""",
                    env=env,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertIn("raised ValueError", done.stdout)

    def test_worker_gpus_inside_inherited_cuda_visible_devices_succeeds(self) -> None:
        for label, env, workers, expected_ids in (
            (
                "exact_match",
                {"CUDA_VISIBLE_DEVICES": "4,5", "ABACUS_WORKER_GPUS": "4,5"},
                2,
                ["4", "5"],
            ),
            (
                "strict_subset_with_spaces",
                {"CUDA_VISIBLE_DEVICES": "4, 5", "ABACUS_WORKER_GPUS": "5"},
                2,
                ["5", "5"],
            ),
        ):
            with self.subTest(case=label):
                done = _run_pool_script(
                    f"""
with tempfile.TemporaryDirectory() as barrier:
    rows = list(walkforward._map_spawned(probe.gpu_env_barrier, [(barrier, {workers})] * {workers}, {workers}))
print(json.dumps(rows))
""",
                    env=env,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                rows = json.loads(done.stdout.strip().splitlines()[-1])
                self.assertEqual(sorted(row[1] for row in rows), expected_ids)

    def test_worker_gpus_outside_inherited_cuda_visible_devices_raises_before_spawning(self) -> None:
        for label, env in (
            ("disjoint", {"CUDA_VISIBLE_DEVICES": "4,5", "ABACUS_WORKER_GPUS": "0,1"}),
            ("partial_escape", {"CUDA_VISIBLE_DEVICES": "4,5", "ABACUS_WORKER_GPUS": "4,1"}),
            ("empty_visible", {"CUDA_VISIBLE_DEVICES": "", "ABACUS_WORKER_GPUS": "0"}),
        ):
            with self.subTest(case=label):
                done = _run_pool_script(
                    """
try:
    list(walkforward._map_spawned(probe.gpu_env, [0.0], 1))
except ValueError as error:
    print("raised ValueError", error)
""",
                    env=env,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertIn("raised ValueError", done.stdout)
                self.assertIn("ABACUS_WORKER_GPUS", done.stdout)
                self.assertIn("CUDA_VISIBLE_DEVICES", done.stdout)

    def test_pin_worker_gpu_sets_cuda_device_order_pci_bus_id_in_spawned_workers(self) -> None:
        done = _run_pool_script(
            """
with tempfile.TemporaryDirectory() as barrier:
    rows = list(walkforward._map_spawned(probe.gpu_env_order, [(barrier, 2), (barrier, 2)], 2))
print(json.dumps(rows))
""",
            env={"ABACUS_WORKER_GPUS": "2,5"},
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        rows = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(sorted(row[1] for row in rows), ["2", "5"])
        self.assertEqual([row[2] for row in rows], ["PCI_BUS_ID", "PCI_BUS_ID"])

    def test_run_matrix_workers_one_cuda_with_pinning_env_uses_pinned_spawn_path(self) -> None:
        from test_model_walkforward import inputs, spec

        sentinel_result: object = ("sentinel-fit-result",)
        captured: list[dict[str, object]] = []

        class StubFuture:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def result(self, timeout: float | None = None) -> bytes:
                return self._payload

        class StubPool:
            def __init__(
                self,
                max_workers: int,
                *,
                mp_context: object = None,
                initializer: object = None,
                initargs: tuple[object, ...] = (),
            ) -> None:
                gpu_q = initargs[2]
                queued = gpu_q.get() if gpu_q is not None else None
                captured.append({
                    "max_workers": max_workers,
                    "initializer": initializer,
                    "queued_gpu": queued,
                    "mps_pipe_prefix": initargs[3],
                })

            def submit(self, fn: object, *args: object) -> StubFuture:
                return StubFuture(pickle.dumps((True, [sentinel_result])))

            def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
                pass

        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("ABACUS_WORKER_GPUS", "ABACUS_MPS_PIPE_PREFIX", "CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY")
        }
        # 1. workers=1 + device="cuda" + ABACUS_WORKER_GPUS="2" -> takes spawned pinned pool path.
        with mock.patch.dict(os.environ, {**clean_env, "ABACUS_WORKER_GPUS": "2"}, clear=True), \
                mock.patch.object(walkforward, "_spawn_reruns_main", return_value=False), \
                mock.patch.object(walkforward, "ProcessPoolExecutor", StubPool):
            out = walkforward.run_matrix([spec()], lambda key: inputs(key[0], key[1]), workers=1, device="cuda")
        self.assertEqual(out, (sentinel_result,))
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["max_workers"], 1)
        self.assertIs(captured[0]["initializer"], walkforward._start_spawned_worker)
        self.assertEqual(captured[0]["queued_gpu"], "2")
        self.assertIsNone(captured[0]["mps_pipe_prefix"])

        # 2. workers=1 + device="cuda" + ABACUS_MPS_PIPE_PREFIX alone -> enters spawn path and refuses.
        with (
            mock.patch.dict(os.environ, {**clean_env, "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"}, clear=True),  # noqa: S108  # literal /tmp fixture path, never opened
            mock.patch.object(walkforward, "_spawn_reruns_main", return_value=False),
            self.assertRaisesRegex(ValueError, "ABACUS_MPS_PIPE_PREFIX"),
        ):
            walkforward.run_matrix([spec()], lambda key: inputs(key[0], key[1]), workers=1, device="cuda")

        # 3. workers=1 + device="cuda" with neither env var set -> stays on map_forked (no spawn).
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch.object(walkforward, "_map_spawned") as spawned, \
                mock.patch.object(walkforward, "fit_one", return_value=sentinel_result):
            out_unpinned = walkforward.run_matrix([spec()], lambda key: inputs(key[0], key[1]), workers=1, device="cuda")
        self.assertEqual(out_unpinned, (sentinel_result,))
        spawned.assert_not_called()

        # 4. workers=1 + device="cpu" with ABACUS_WORKER_GPUS="2" -> stays on map_forked (no spawn).
        with mock.patch.dict(os.environ, {**clean_env, "ABACUS_WORKER_GPUS": "2"}, clear=True), \
                mock.patch.object(walkforward, "_map_spawned") as spawned, \
                mock.patch.object(walkforward, "fit_one", return_value=sentinel_result):
            out_cpu = walkforward.run_matrix([spec()], lambda key: inputs(key[0], key[1]), workers=1, device="cpu")
        self.assertEqual(out_cpu, (sentinel_result,))
        spawned.assert_not_called()

    def test_eight_gpu_recorded_job_plan_covers_all_eight_gpus_and_passes_compare(self) -> None:
        """Host-side proof for HIGH F: 2 x count legal jobs across 8 workers cover GPUs 0..7."""
        done = _run_pool_script(
            """
import numpy as np
from pathlib import Path
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.job_records import (
    JobRecordStore,
    compare_record_dirs,
    device_class_string,
    job_key,
)
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.search import ResultRecord

gpu_count = 8
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
jobs = [
    ("fit", None, "cpu", cell, "V2-D1-L6-W8-DR0-LM0-G30", seed, fold_id, head, neural, 0.0, 30)
    for fold_id in range(gpu_count)
    for seed in (0, 1)
]
with tempfile.TemporaryDirectory() as barrier, tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
    # Barrier forces all 8 spawned workers to start and hold their pinned GPU before completing.
    wave_1 = list(walkforward._map_spawned(probe.gpu_env_barrier, [(barrier, gpu_count)] * gpu_count, gpu_count))
    wave_2 = list(walkforward._map_spawned(probe.gpu_env, [0.05] * gpu_count, gpu_count))
    assignments = wave_1 + wave_2
    dcls = device_class_string("cpu")
    store_a = JobRecordStore(tmp_a, bundle_digest="a" * 64, code_digest="b" * 64, device_class=dcls, mps=False)
    store_b = JobRecordStore(tmp_b, bundle_digest="a" * 64, code_digest="b" * 64, device_class=dcls, mps=True)
    losses = np.linspace(1.0, 0.2, 20, dtype=np.float64)
    for job, row in zip(jobs, assignments, strict=True):
        gpu_idx = int(row[1])
        rec = ResultRecord(
            cell=cell,
            config_id="V2-D1-L6-W8-DR0-LM0-G30",
            seed=job[5],
            folds=(job[6],),
            predictions=np.array([0.1 * gpu_idx], dtype=np.float64),
            labels=np.array([0.2], dtype=np.float64),
            mask=np.array([True], dtype=np.bool_),
            complete=True,
        )
        ident = store_a.identity_for(job)
        key = job_key(ident)
        store_a.save(key, ident, rec, losses, gpu_index=gpu_idx, gpu_uuid=f"uuid-{gpu_idx}")
        store_b.save(
            key, ident, rec, losses,
            gpu_index=gpu_idx, gpu_uuid=f"uuid-{gpu_idx}",
            mps_pipe=f"/tmp/nvidia-mps-{gpu_idx}", mps_pipe_live=True,
        )
    rep_ok = compare_record_dirs(tmp_a, tmp_b, require_mps_differ=True, require_gpus=gpu_count)
    rep_9 = compare_record_dirs(tmp_a, tmp_b, require_mps_differ=True, require_gpus=gpu_count + 1)
    print(json.dumps({
        "n_jobs": len(jobs),
        "wave_1_gpus": sorted(int(r[1]) for r in wave_1),
        "gpus_b": list(rep_ok.gpu_uuids_b),
        "rep_ok": rep_ok.ok,
        "rep_9": rep_9.ok,
    }))
""",
            env={"ABACUS_WORKER_GPUS": "0,1,2,3,4,5,6,7"},
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["n_jobs"], 16)
        self.assertEqual(out["wave_1_gpus"], list(range(8)))
        self.assertEqual(out["gpus_b"], [f"uuid-{i}" for i in range(8)])
        self.assertTrue(out["rep_ok"])
        self.assertFalse(out["rep_9"])


if __name__ == "__main__":
    unittest.main()
