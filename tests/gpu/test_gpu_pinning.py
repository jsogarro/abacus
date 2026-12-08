"""GPU-box verification for per-worker GPU pinning and MPS pipe enforcement (T5).

Skipped without a CUDA device. Run on the GPU pilot box with:
    python -m unittest -v tests/gpu/test_gpu_pinning.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))

CUDA = torch.cuda.is_available()

_FIT_SCRIPT = """
import json, sys, torch
sys.path[:0] = json.loads(sys.argv[1])
from abacus_core.model.walkforward import cuda_determinism, run_matrix
from test_model_walkforward import inputs, spec

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
specs = [spec(seed=s, epochs=20) for s in (0, 1)] + [spec(seed=0, fold_id=1, epochs=20)]
make = lambda key: inputs(key[0], key[1], arm=key[2])
workers = int(sys.argv[2])
with cuda_determinism("cuda"):
    results = run_matrix(specs, make, workers=workers, device="cuda")
print(json.dumps([
    [
        r.losses,
        [f.value for f in r.forecasts],
        r.h0.view(torch.int32).flatten().tolist(),
        [a.view(torch.int32).flatten().tolist() for a in r.attention],
        r.device,
        r.device_class["gpu_name"],
        r.peak_device_bytes > 0,
    ]
    for r in results
]))
"""

_DISPATCH_SCRIPT = """
import json, sys, torch
sys.path[:0] = json.loads(sys.argv[1])
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.search import ResultRecord
from abacus_core.tuning.v2_launch import _dispatch

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
jobs = [
    ("checkpoints", provider, "cuda", cell, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (20,)),
    ("fit", provider, "cuda", cell, "V2-D1-L6-W8-DR0-LM0-G30", 0, 1, head, neural, 0.0, 30),
]
results = _dispatch(jobs, workers=int(sys.argv[2]))
flat = []
for item in results:
    rows = (item,) if isinstance(item, ResultRecord) else item
    for rec in rows:
        flat.append([
            rec.config_id,
            rec.seed,
            list(rec.folds),
            rec.complete,
            rec.predictions.tobytes().hex(),
            rec.labels.tobytes().hex(),
            rec.mask.tobytes().hex(),
        ])
print(json.dumps(flat))
"""

_MISMATCH_SCRIPT = """
import json, sys, torch
sys.path[:0] = json.loads(sys.argv[1])
import _spawn_probe as probe
from abacus_core.model import walkforward

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
try:
    list(walkforward._map_spawned(probe.gpu_env, [0.0], 1))
except walkforward.WorkerSetupError as error:
    print("refused:", error)
"""

_RECORDED_GPU_META_SCRIPT = """
import json, sys, tempfile, torch
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
from abacus_core.tuning.job_records import (
    JobRecordStore,
    compare_record_dirs,
    device_class_string,
    read_job_record,
)
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.v2_launch import _dispatch

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
workers = int(sys.argv[2])
gpu_count = int(sys.argv[3])
n_folds = max(2, gpu_count)
provider = SyntheticProvider(horizons=(1,), folds_per_horizon=n_folds)
head = HeadSpec(3, 12)
neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=6, weight_decay=0.1, rgat_layers=1)
cell = Cell(horizon=1, supervision="cpi_only")
# Submit at least 2 x gpu_count legal jobs (valid VALIDATION_SEEDS across folds) so every visible GPU fits.
jobs = [
    ("fit", provider, "cuda", cell, "V2-D1-L6-W8-DR0-LM0-G30", seed, fold_id, head, neural, 0.0, 30)
    for fold_id in range(n_folds)
    for seed in (0, 1)
]
dcls = device_class_string("cuda")
with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
    store_a = JobRecordStore(tmp_a, bundle_digest="a" * 64, code_digest="b" * 64, device_class=dcls, mps=False)
    store_b = JobRecordStore(tmp_b, bundle_digest="a" * 64, code_digest="b" * 64, device_class=dcls, mps=True)
    _dispatch(jobs, workers=workers, record_store=store_a)
    _dispatch(jobs, workers=workers, record_store=store_b)
    recs_a = [read_job_record(p) for p in sorted(Path(tmp_a).glob("*.pkl"))]
    recs_b = [read_job_record(p) for p in sorted(Path(tmp_b).glob("*.pkl"))]
    rep_gpus_ok = compare_record_dirs(tmp_a, tmp_b, require_gpus=gpu_count)
    rep_too_many = compare_record_dirs(tmp_a, tmp_b, require_gpus=gpu_count + 1)
    rep_fake_mps = compare_record_dirs(tmp_a, tmp_b, require_mps_differ=True)
    print(json.dumps({
        "n_jobs": len(jobs),
        "gpu_indices_a": sorted({r.gpu_index for r in recs_a}),
        "gpu_uuids_a": sorted({r.gpu_uuid for r in recs_a}),
        "gpu_indices_b": sorted({r.gpu_index for r in recs_b}),
        "gpu_uuids_b": sorted({r.gpu_uuid for r in recs_b}),
        "rep_gpus_ok": rep_gpus_ok.ok,
        "rep_too_many": rep_too_many.ok,
        "rep_fake_mps": rep_fake_mps.ok,
    }))
"""


def _run_gpu_script(
    script: str,
    args: list[str],
    *,
    env: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged = dict(os.environ)
    for key in ("ABACUS_WORKER_GPUS", "ABACUS_MPS_PIPE_PREFIX", "CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY"):
        merged.pop(key, None)
    for key, value in (env or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    merged["PYTHONHASHSEED"] = "0"
    return subprocess.run(
        [sys.executable, "-c", script, json.dumps(sys.path), *args],
        capture_output=True,
        text=True,
        check=False,
        env=merged,
    )


@unittest.skipUnless(CUDA, "needs a CUDA device")
class GpuPinningTests(unittest.TestCase):
    def test_fits_on_each_gpu_k_equal_serial_gpu_0_byte_for_byte(self) -> None:
        serial_run = _run_gpu_script(_FIT_SCRIPT, ["1"], env={"CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(serial_run.returncode, 0, serial_run.stderr[-2000:])
        serial = json.loads(serial_run.stdout.strip().splitlines()[-1])

        count = torch.cuda.device_count()
        for gpu_index in range(count):
            expected_uuid = f"GPU-{str(torch.cuda.get_device_properties(gpu_index).uuid).strip().removeprefix('GPU-').lower()}"
            expected_name = torch.cuda.get_device_name(gpu_index)
            with self.subTest(gpu=gpu_index):
                pinned = _run_gpu_script(
                    _FIT_SCRIPT,
                    ["2"],
                    env={"ABACUS_WORKER_GPUS": str(gpu_index)},
                )
                self.assertEqual(pinned.returncode, 0, pinned.stderr[-2000:])
                rows = json.loads(pinned.stdout.strip().splitlines()[-1])
                self.assertEqual(len(rows), len(serial))
                for ref, actual in zip(serial, rows, strict=True):
                    self.assertEqual(actual[:5], ref[:5])
                    self.assertEqual(actual[5], expected_name)
                    self.assertTrue(actual[6])
                uuid_lines = re.findall(
                    rf"^worker \d+ gpu {gpu_index} uuid {re.escape(expected_uuid)}$",
                    pinned.stderr,
                    flags=re.MULTILINE,
                )
                self.assertGreaterEqual(len(uuid_lines), 1, pinned.stderr[-1000:])

    def test_v2_dispatch_across_gpus_equals_serial_gpu_0_byte_for_byte(self) -> None:
        serial_run = _run_gpu_script(_DISPATCH_SCRIPT, ["1"], env={"CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(serial_run.returncode, 0, serial_run.stderr[-2000:])
        serial = json.loads(serial_run.stdout.strip().splitlines()[-1])

        gpu_list = ",".join(str(i) for i in range(torch.cuda.device_count()))
        pinned_run = _run_gpu_script(
            _DISPATCH_SCRIPT,
            [str(min(2, torch.cuda.device_count()))],
            env={"ABACUS_WORKER_GPUS": gpu_list},
        )
        self.assertEqual(pinned_run.returncode, 0, pinned_run.stderr[-2000:])
        pinned = json.loads(pinned_run.stdout.strip().splitlines()[-1])
        self.assertEqual(pinned, serial)

    def test_mismatched_pipe_dir_is_refused_on_gpu(self) -> None:
        done = _run_gpu_script(
            _MISMATCH_SCRIPT,
            [],
            env={
                "ABACUS_WORKER_GPUS": "0",
                "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
                "CUDA_MPS_PIPE_DIRECTORY": "/tmp/nvidia-mps-1",  # noqa: S108  # literal /tmp fixture path, never opened
            },
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("refused:", done.stdout)

    def test_recorded_gpu_dispatch_writes_worker_gpu_index_and_uuid(self) -> None:
        count = torch.cuda.device_count()
        gpu_list = ",".join(str(i) for i in range(count))
        expected_uuids = sorted(
            f"GPU-{str(torch.cuda.get_device_properties(i).uuid).strip().removeprefix('GPU-').lower()}"
            for i in range(count)
        )
        done = _run_gpu_script(
            _RECORDED_GPU_META_SCRIPT,
            [str(max(2, count)), str(count)],
            env={"ABACUS_WORKER_GPUS": gpu_list},
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(out["n_jobs"], 2 * count)
        self.assertEqual(out["gpu_indices_a"], list(range(count)))
        self.assertEqual(out["gpu_uuids_a"], expected_uuids)
        self.assertEqual(out["gpu_indices_b"], list(range(count)))
        self.assertEqual(out["gpu_uuids_b"], expected_uuids)
        self.assertTrue(out["rep_gpus_ok"])
        self.assertFalse(out["rep_too_many"])
        self.assertFalse(out["rep_fake_mps"])


if __name__ == "__main__":
    unittest.main()
