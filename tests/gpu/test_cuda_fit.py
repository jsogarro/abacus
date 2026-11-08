"""The CUDA fit path on a real GPU: determinism, proof of use and agreement with the CPU (D-080).

Not part of the required suites: it needs a CUDA device, so every test skips without one. Run it on
the GPU box with ``python -m unittest discover tests/gpu``; the benchmark's preflight is meant to run it
and refuse to start if it fails. It reuses the synthetic fold builders of ``tests/shared``.
"""
import contextlib
import dataclasses
import functools
import json
import os
import pickle
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))

from _production import production_inputs, production_spec  # noqa: E402
from abacus_core.model import walkforward  # noqa: E402
from abacus_core.model.walkforward import cuda_determinism, fit_one  # noqa: E402
from test_model_walkforward import bits, inputs, spec  # noqa: E402

CUDA = torch.cuda.is_available()
# DU-008 (docs/DECISIONS.md): with dropout 0 and the same seed and inputs, max |forecast_cpu - forecast_cuda|
# <= 1e-4 x the target's training scale, per forecast. Declared before any GPU result; a miss is a finding
# reported to the owner, and this constant is never raised to fit the data.
CPU_CUDA_BOUND = 1e-4

_WORKER_SCRIPT = """
import json, sys, torch
sys.path[:0] = json.loads(sys.argv[2])
from abacus_core.model.walkforward import cuda_determinism, device_timing, run_matrix
from test_model_walkforward import inputs, spec
from _production import production_inputs, production_spec
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
if sys.argv[3] == "production":                 # the shape the run fits: 30 nodes, 400 edges, hidden 16, 20 epochs, head on
    specs = [production_spec(seed=s) for s in (0, 1)]
    make = lambda key: production_inputs()
else:
    specs = [spec(seed=s, epochs=3) for s in (0, 1, 2)] + [spec(seed=0, fold_id=1, epochs=3)]
    make = lambda key: inputs(key[0], key[1], arm=key[2])
fork_refused = False
if sys.argv[4:] == ["cuda-fit-first"]:          # a parent that has used CUDA: fork is refused, spawn still works (D-083)
    from abacus_core.model.walkforward import fit_one, map_forked
    with cuda_determinism("cuda"):
        fit_one(spec(epochs=1), inputs(), device="cuda")
    assert torch.cuda.is_initialized()
    try:
        list(map_forked(lambda x: x, [1, 2], 2, device="cuda"))
    except RuntimeError as error:
        fork_refused = "run_matrix" in str(error) and "spawn" in str(error)
if sys.argv[4:] == ["cpu-fit-first"]:           # the notebook fits on the CPU in its own process before 6a.EXE
    from abacus_core.model.walkforward import fit_one
    fit_one(spec(epochs=2), inputs())
with cuda_determinism("cuda"):
    results = run_matrix(specs, make, workers=int(sys.argv[1]), device="cuda")
device_timing(results, "cuda", wall_seconds=1.0)
print(json.dumps({"fits": [[r.losses, [f.value for f in r.forecasts], r.h0.view(torch.int32).flatten().tolist(),
                            [a.view(torch.int32).flatten().tolist() for a in r.attention],
                            r.device, r.peak_device_bytes > 0] for r in results],
                  "parent_initialised_cuda": torch.cuda.is_initialized(), "fork_refused": fork_refused}))
"""

_PREFLIGHT_SCRIPT = """
import sys, torch
from abacus_core.model.walkforward import cuda_determinism, cuda_preflight
with cuda_determinism("cuda"):
    cuda_preflight("cuda")
print(torch.cuda.is_initialized())
"""


def setUpModule():
    global _previous, _stack
    _previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    _stack = contextlib.ExitStack()
    if CUDA:
        _stack.enter_context(cuda_determinism("cuda"))


def tearDownModule():
    _stack.close()
    torch.use_deterministic_algorithms(_previous[0])
    torch.set_num_threads(_previous[1])


@unittest.skipUnless(CUDA, "needs a CUDA device")
class CudaFitTests(unittest.TestCase):
    def test_a_fit_runs_on_the_gpu_and_returns_cpu_tensors(self):
        seen = []
        real = walkforward.build_model

        def spy(*args, **kwargs):
            seen.append(model := real(*args, **kwargs))
            return model

        with mock.patch.object(walkforward, "build_model", spy):
            result = fit_one(spec(epochs=2), inputs(head=True), device="cuda")
        self.assertEqual((result.device, result.h0.device.type), ("cuda", "cpu"))
        self.assertGreater(result.peak_device_bytes, 0)
        self.assertTrue(all(p.device.type == "cuda" for p in seen[0].parameters()))
        self.assertTrue(all(e.device.type == "cpu" for e in (*result.attention, *result.embeddings)))
        self.assertTrue(all(torch.isfinite(torch.tensor(f.value)) for f in result.forecasts))

    def test_the_device_class_names_this_gpu_cuda_and_torch(self):
        result = fit_one(spec(epochs=1), inputs(), device="cuda")
        self.assertEqual(result.device_class["gpu_name"], torch.cuda.get_device_name(0))
        self.assertEqual((result.device_class["cuda"], result.device_class["torch"]),
                         (torch.version.cuda, torch.__version__))

    def test_the_peak_is_this_fits_not_an_earlier_allocation(self):        # kills: reset_peak_memory_stats dropped
        torch.empty(32 * 2**20, dtype=torch.float32, device="cuda")        # 128 MiB, freed at once
        self.assertLess(fit_one(spec(epochs=1), inputs(), device="cuda").peak_device_bytes, 128 * 2**20)

    def test_a_model_left_on_the_cpu_is_refused(self):                     # kills: parameters-on-GPU check dropped
        with mock.patch.object(torch.nn.Module, "to", lambda self, *args, **kwargs: self):
            with self.assertRaisesRegex(RuntimeError, "not on the GPU"):
                fit_one(spec(epochs=1), inputs(), device="cuda")

    def test_a_fit_that_allocated_no_device_memory_is_refused(self):       # kills: peak > 0 check dropped
        with mock.patch.object(torch.cuda, "max_memory_allocated", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "allocated no device memory"):
                fit_one(spec(epochs=1), inputs(), device="cuda")

    def test_the_clock_waits_for_the_queued_kernels(self):                 # kills: synchronize dropped
        with mock.patch.object(torch.cuda, "synchronize", wraps=torch.cuda.synchronize) as sync:
            fit_one(spec(epochs=1), inputs(), device="cuda")
        sync.assert_called()

    def test_a_head_left_on_the_cpu_is_refused(self):                      # kills: the check covering only the model
        class StuckHead(torch.nn.Linear):
            def to(self, *args, **kwargs):
                return self

        data = dataclasses.replace(production_inputs(), make_head=functools.partial(StuckHead, 2, 1))
        with self.assertRaisesRegex(RuntimeError, "not on the GPU"):
            fit_one(production_spec(), data, device="cuda")

    def test_a_production_shape_rerun_is_bit_identical(self):         # PR-19.6 at 30 nodes, 400 edges, hidden 16, 20 epochs, head on
        data = production_inputs()
        first, again = (fit_one(production_spec(), data, device="cuda") for _ in range(2))
        self.assertEqual(first.losses, again.losses)
        self.assertEqual([f.value for f in first.forecasts], [f.value for f in again.forecasts])
        for a, b in zip((first.h0, *first.attention, *first.embeddings), (again.h0, *again.attention, *again.embeddings)):
            self.assertTrue(torch.equal(bits(a), bits(b)))

    def test_reruns_are_bit_identical(self):                          # PR-19.6 on one GPU, driver and torch
        data = inputs()
        first, again = (fit_one(spec(epochs=3), data, device="cuda") for _ in range(2))
        self.assertEqual(first.losses, again.losses)
        self.assertEqual([f.value for f in first.forecasts], [f.value for f in again.forecasts])
        self.assertTrue(torch.equal(bits(first.h0), bits(again.h0)))

    def test_the_run_identity_is_the_same_inputs_digest_as_cpu(self):
        data = inputs(head=True)
        self.assertEqual(fit_one(spec(epochs=1), data).inputs_digest,
                         fit_one(spec(epochs=1), data, device="cuda").inputs_digest)

    def test_cpu_and_cuda_agree_within_the_bound_without_dropout(self):
        """DU-008 (b) at the run's shape: 20 epochs, hidden 16, 30 nodes, the linear head on."""
        data = production_inputs()
        on_cpu = fit_one(production_spec(dropout=0.0), data)
        on_gpu = fit_one(production_spec(dropout=0.0), data, device="cuda")
        bound = CPU_CUDA_BOUND * float(data.scale.scale[0])
        gaps = [abs(a.value - b.value) for a, b in zip(on_cpu.forecasts, on_gpu.forecasts)]
        self.assertEqual(len(gaps), len(on_cpu.forecasts))
        self.assertLessEqual(max(gaps), bound, f"max |dforecast| {max(gaps):.3g} against bound {bound:.3g}")

    @unittest.skipUnless(os.environ.get("ABACUS_REAL_FOLD"), "set ABACUS_REAL_FOLD to a file written by the 6a.EXE cell (ABACUS_6A_FOLD_DUMP)")
    def test_cpu_and_cuda_agree_within_the_bound_on_a_real_fold_without_dropout(self):
        """DU-008 (b) on the first fold the 6a.EXE cell fits, with the real inputs and the real spec, dropout set to 0."""
        run, data = pickle.loads(Path(os.environ["ABACUS_REAL_FOLD"]).read_bytes())   # a file this repo's own cell wrote
        run = dataclasses.replace(run, dropout=0.0)
        on_cpu, on_gpu = fit_one(run, data), fit_one(run, data, device="cuda")
        bound = CPU_CUDA_BOUND * float(data.scale.scale[0])
        gaps = [abs(a.value - b.value) for a, b in zip(on_cpu.forecasts, on_gpu.forecasts)]
        self.assertEqual(len(gaps), len(on_cpu.forecasts))
        self.assertGreater(len(gaps), 0)
        self.assertLessEqual(max(gaps), bound, f"max |dforecast| {max(gaps):.3g} against bound {bound:.3g} (ratio {max(gaps) / bound:.3g})")


@unittest.skipUnless(CUDA, "needs a CUDA device")
class SpawnedWorkerTests(unittest.TestCase):
    """Each run is a fresh interpreter, so the parent's CUDA state is the run's own, not left by the tests above."""

    def run_workers(self, workers, shape="toy", *extra):
        done = subprocess.run(
            [sys.executable, "-c", _WORKER_SCRIPT, str(workers), json.dumps(sys.path), shape, *extra],
            capture_output=True, text=True, env=os.environ | {"PYTHONHASHSEED": "0"}, check=False)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_two_spawned_workers_equal_one_bit_for_bit_and_ran_on_the_gpu(self):
        serial, parallel = self.run_workers(1)["fits"], self.run_workers(2)
        self.assertEqual(serial, parallel["fits"])
        self.assertTrue(all(row[4] == "cuda" and row[5] for row in parallel["fits"]))

    def test_two_spawned_workers_equal_one_bit_for_bit_at_the_run_shape(self):
        serial, parallel = self.run_workers(1, "production")["fits"], self.run_workers(2, "production")["fits"]
        self.assertEqual(serial, parallel)

    def test_the_kernel_preflight_runs_in_spawned_workers_and_leaves_the_parent_uninitialised(self):
        done = subprocess.run([sys.executable, "-c", _PREFLIGHT_SCRIPT], capture_output=True, text=True, check=False,
                              env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(done.stdout.strip().splitlines()[-1], "False")

    def test_a_cpu_fit_in_the_parent_does_not_stop_spawned_cuda_workers(self):   # the 2026-11-08 full-run failure (#215)
        serial, parallel = self.run_workers(1)["fits"], self.run_workers(2, "toy", "cpu-fit-first")
        self.assertEqual(serial, parallel["fits"])
        self.assertTrue(all(row[4] == "cuda" for row in parallel["fits"]))

    def test_a_parent_that_has_used_cuda_still_runs_spawned_cuda_workers(self):   # D-083: spawn, never fork
        serial, spawned = self.run_workers(1, "toy", "cuda-fit-first"), self.run_workers(2, "toy", "cuda-fit-first")
        self.assertTrue(spawned["parent_initialised_cuda"])                       # the premise: this parent did use CUDA
        self.assertTrue(spawned["fork_refused"])
        self.assertEqual(serial["fits"], spawned["fits"])                         # losses, forecasts, h0 and attention, bit for bit
        self.assertTrue(all(row[4] == "cuda" and row[5] for row in spawned["fits"]))

    def test_the_parent_of_spawned_workers_never_initialises_cuda(self):   # D-080: the NVML check
        self.assertFalse(self.run_workers(2)["parent_initialised_cuda"])


if __name__ == "__main__":
    unittest.main()
