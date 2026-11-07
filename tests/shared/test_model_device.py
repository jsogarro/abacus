"""Device threading for the fit path: the CPU default is unchanged and a CUDA request fails closed.

The CUDA happy path needs a GPU and runs in ``tests/gpu``; here ``torch.cuda`` is mocked, so these
tests pin what is refused and what is left untouched, not what a GPU computes.
"""
import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from abacus_core.model import walkforward
from abacus_core.model.artefacts import prereg_digest, read_fit, write_fit
from abacus_core.model.walkforward import (
    FitResult, cuda_determinism, device_timing, fit_one, map_forked, run_matrix,
)
from test_model_walkforward import bits, inputs, spec
from test_model_walkforward import setUpModule, tearDownModule  # noqa: F401  one thread, deterministic (PR-19.6)

READY = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def cuda_present():
    return mock.patch.object(torch.cuda, "is_available", return_value=True)


@contextlib.contextmanager
def backend_flags(**flags):
    """Set ``matmul_tf32``, ``cudnn_tf32`` and ``benchmark`` (default off: cuDNN's own TF32 default is on)."""
    wanted = {"matmul_tf32": False, "cudnn_tf32": False, "benchmark": False} | flags
    places = {"matmul_tf32": (torch.backends.cuda.matmul, "allow_tf32"), "cudnn_tf32": (torch.backends.cudnn, "allow_tf32"),
              "benchmark": (torch.backends.cudnn, "benchmark")}
    saved = {key: getattr(*place) for key, place in places.items()}
    try:
        for key, place in places.items():
            setattr(*place, wanted[key])
        yield
    finally:
        for key, place in places.items():
            setattr(*place, saved[key])


class CpuDefaultTests(unittest.TestCase):
    def test_explicit_cpu_is_bit_identical_to_the_default_and_records_it(self):
        data = inputs()
        default, explicit = fit_one(spec(epochs=2), data), fit_one(spec(epochs=2), data, device="cpu")
        self.assertEqual(default.losses, explicit.losses)
        self.assertTrue(torch.equal(bits(default.h0), bits(explicit.h0)))
        self.assertEqual((explicit.device, explicit.peak_device_bytes), ("cpu", 0))

    def test_unknown_device_strings_are_rejected(self):
        for device in ("tpu", "gpu", "cuda:0", "CUDA", "", "mps"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "device"):
                fit_one(spec(epochs=1), inputs(), device=device)
        with self.assertRaisesRegex(ValueError, "device"):
            run_matrix([spec(epochs=1)], lambda key: inputs(), device="tpu")

    def test_run_matrix_forwards_the_device(self):
        with mock.patch.object(walkforward, "fit_one", wraps=fit_one) as fit:
            run_matrix([spec(epochs=1)], lambda key: inputs(), device="cpu")
        self.assertEqual(fit.call_args.kwargs["device"], "cpu")


class CudaRefusalTests(unittest.TestCase):
    def refused(self, pattern, env=READY, **flags):
        with cuda_present(), backend_flags(**flags), mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(RuntimeError, pattern):
                fit_one(spec(epochs=1), inputs(), device="cuda")

    def test_cuda_unavailable_raises(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False), mock.patch.dict(os.environ, READY):
            with self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
                fit_one(spec(epochs=1), inputs(), device="cuda")

    def test_cublas_workspace_config_must_be_set_to_a_deterministic_value(self):
        without = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
        with cuda_present(), backend_flags(), mock.patch.dict(os.environ, without, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CUBLAS_WORKSPACE_CONFIG"):
                fit_one(spec(epochs=1), inputs(), device="cuda")
        self.refused("CUBLAS_WORKSPACE_CONFIG", {"CUBLAS_WORKSPACE_CONFIG": ":8:8"})
        for accepted in (":4096:8", ":16:8"):
            with self.subTest(accepted=accepted), cuda_present(), backend_flags(), \
                    mock.patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": accepted}):
                walkforward.require_cuda_ready()

    def test_tf32_and_cudnn_benchmark_are_refused(self):
        for flag, pattern in (("matmul_tf32", "TF32"), ("cudnn_tf32", "TF32"), ("benchmark", "benchmark")):
            with self.subTest(flag=flag):
                self.refused(pattern, **{flag: True})

    def test_the_safe_settings_are_accepted(self):
        with cuda_present(), backend_flags(), mock.patch.dict(os.environ, READY):
            walkforward.require_cuda_ready()


class ForkGuardTests(unittest.TestCase):
    def test_a_parent_that_initialised_cuda_cannot_fork_cuda_workers(self):
        with mock.patch.object(torch.cuda, "is_initialized", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "initialised CUDA"):
                list(map_forked(lambda x: x, [1, 2], 2, device="cuda"))
            self.assertEqual(list(map_forked(lambda x: x, [1, 2], 2)), [1, 2])             # CPU workers are unaffected
            self.assertEqual(list(map_forked(lambda x: x, [1, 2], 1, device="cuda")), [1, 2])   # no fork, no hazard

    def test_run_matrix_applies_the_guard_before_any_fit(self):
        with mock.patch.object(torch.cuda, "is_initialized", return_value=True), cuda_present(), \
                backend_flags(), mock.patch.dict(os.environ, READY), mock.patch.object(walkforward, "fit_one") as fit:
            with self.assertRaisesRegex(RuntimeError, "initialised CUDA"):
                run_matrix([spec(epochs=1), spec(seed=1, epochs=1)], lambda key: inputs(), workers=2, device="cuda")
        fit.assert_not_called()


class CudaDeterminismTests(unittest.TestCase):
    def test_cpu_changes_nothing(self):
        before = dict(os.environ)
        with cuda_determinism("cpu"):
            self.assertEqual(dict(os.environ), before)

    def test_cuda_sets_the_flags_for_the_block_and_restores_them(self):
        names = ("CUBLAS_WORKSPACE_CONFIG", "PYTORCH_NVML_BASED_CUDA_CHECK")
        saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                 torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
        clean = {k: v for k, v in os.environ.items() if k not in names}
        try:
            with cuda_present(), mock.patch.dict(os.environ, clean, clear=True):
                with cuda_determinism("cuda"):
                    self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
                    self.assertEqual(os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"], "1")
                    self.assertFalse(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
                    self.assertFalse(torch.backends.cudnn.benchmark)
                    self.assertTrue(torch.backends.cudnn.deterministic)
                    walkforward.require_cuda_ready()
                self.assertFalse(any(n in os.environ for n in names))
                self.assertTrue(torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32)
                self.assertTrue(torch.backends.cudnn.benchmark)
                self.assertFalse(torch.backends.cudnn.deterministic)
        finally:
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = saved

    def test_cuda_requested_but_unavailable_fails_before_the_block_runs(self):
        ran = []
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA is not available"), cuda_determinism("cuda"):
                ran.append(True)
        self.assertEqual(ran, [])

    def test_unknown_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"), cuda_determinism("tpu"):
            pass


class DeviceTimingTests(unittest.TestCase):
    def fits(self, device, peak, wall=1800.0):
        base = fit_one(spec(epochs=1), inputs())
        return [base._replace(device=device, peak_device_bytes=peak, wall_seconds=wall)] * 2

    def test_cpu_timing_names_the_device_and_charges_no_gpu_time(self):
        self.assertEqual(device_timing(self.fits("cpu", 0), "cpu"), {"device": "cpu", "fit_gpu_hours": 0.0})

    def test_cuda_timing_reports_the_gpu_and_the_peak(self):
        with mock.patch.object(torch.cuda, "get_device_name", return_value="RTX 5090"):
            timing = device_timing(self.fits("cuda", 3 * 2**20), "cuda")
        self.assertEqual(timing, {"device": "cuda", "gpu_name": "RTX 5090", "peak_device_mib_max": 3.0,
                                  "fit_gpu_hours": 1.0})

    def test_a_result_from_another_device_or_without_gpu_memory_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "ran on 'cpu'"):
            device_timing(self.fits("cpu", 0), "cuda")
        with self.assertRaisesRegex(RuntimeError, "peak device memory"):
            device_timing(self.fits("cuda", 0), "cuda")
        with self.assertRaisesRegex(RuntimeError, "ran on 'cuda'"):
            device_timing(self.fits("cuda", 1), "cpu")


class ArtefactDeviceTests(unittest.TestCase):
    def write(self, result, root):
        return write_fit(result, Path(root), code_commit="0" * 40, prereg_hash=prereg_digest(Path(__file__).parents[2]))

    def test_device_is_part_of_the_run_identity(self):
        cpu = fit_one(spec(epochs=1), inputs())
        gpu = cpu._replace(device="cuda", peak_device_bytes=1)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            cpu_fit, gpu_fit = read_fit(self.write(cpu, a)), read_fit(self.write(gpu, b))
        self.assertEqual(cpu_fit.record["identity"]["device"], "cpu")
        self.assertEqual(gpu_fit.record["identity"]["device"], "cuda")
        self.assertNotEqual(cpu_fit.manifest.config_hash, gpu_fit.manifest.config_hash)

    def test_gpu_hours_are_wall_time_for_cuda_fits_only(self):
        cpu = fit_one(spec(epochs=1), inputs())
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            on_cpu = read_fit(self.write(cpu._replace(wall_seconds=7200.0), a)).manifest.gpu_hours
            on_gpu = read_fit(self.write(cpu._replace(device="cuda", peak_device_bytes=1, wall_seconds=7200.0), b)).manifest.gpu_hours
        self.assertEqual((on_cpu, on_gpu), (0.0, 2.0))

    def test_a_tampered_device_no_longer_reproduces_the_config_hash(self):
        import json
        cpu = fit_one(spec(epochs=1), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            record = json.loads((path / "forecasts.json").read_text())
            record["identity"]["device"] = "cuda"
            (path / "forecasts.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "config_hash"):
                read_fit(path)


if __name__ == "__main__":
    unittest.main()
