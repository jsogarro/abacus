"""Device threading for the fit path: the CPU default is unchanged and a CUDA request fails closed.

The CUDA happy path needs a GPU and runs in ``tests/gpu``; here ``torch.cuda`` is mocked, so these
tests pin what is refused and what is left untouched, not what a GPU computes.
"""
import contextlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from abacus_core.model import walkforward
from abacus_core.model.artefacts import prereg_digest, read_fit, write_fit
from abacus_core.model.walkforward import (
    FitResult, cuda_determinism, cuda_preflight, device_timing, fit_one, map_forked, run_matrix,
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

    def test_run_matrix_forwards_a_non_default_device_to_every_fit(self):
        with mock.patch.object(walkforward, "fit_one", return_value=object()) as fit:
            run_matrix([spec(epochs=1), spec(seed=1, epochs=1)], lambda key: inputs(), device="cuda")
        self.assertEqual([call.kwargs["device"] for call in fit.call_args_list], ["cuda", "cuda"])

    def test_map_forked_rejects_an_unknown_device_even_with_one_worker(self):
        with self.assertRaisesRegex(ValueError, "device"):
            list(map_forked(lambda x: x, [1], 1, device="tpu"))

    def test_a_cpu_fit_records_its_device_class(self):
        result = fit_one(spec(epochs=1), inputs())
        self.assertEqual(result.device_class, {"device": "cpu", "torch": torch.__version__})


class DeviceClassTests(unittest.TestCase):
    def test_a_cuda_class_names_the_gpu_cuda_torch_and_driver(self):
        with mock.patch.object(torch.cuda, "get_device_name", return_value="RTX 5090"), \
                mock.patch.object(torch.version, "cuda", "12.8"), \
                mock.patch.object(walkforward, "_driver_version", return_value="570.86"):
            self.assertEqual(walkforward.device_class("cuda"), {
                "device": "cuda", "gpu_name": "RTX 5090", "cuda": "12.8", "torch": torch.__version__, "driver": "570.86"})

    def test_the_driver_comes_from_nvml_and_is_none_when_nvml_is_missing(self):
        class Nvml:
            calls = []
            nvmlInit = staticmethod(lambda: Nvml.calls.append("init"))
            nvmlSystemGetDriverVersion = staticmethod(lambda: b"570.86")
            nvmlShutdown = staticmethod(lambda: Nvml.calls.append("shutdown"))

        with mock.patch.object(walkforward.importlib, "import_module", return_value=Nvml):
            self.assertEqual(walkforward._driver_version(), "570.86")
        self.assertEqual(Nvml.calls, ["init", "shutdown"])
        with mock.patch.object(walkforward.importlib, "import_module", side_effect=ImportError):
            self.assertIsNone(walkforward._driver_version())

    def test_an_unknown_device_has_no_class(self):
        with self.assertRaisesRegex(ValueError, "device"):
            walkforward.device_class("tpu")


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


class PreflightTests(unittest.TestCase):
    def test_cpu_runs_nothing(self):
        with mock.patch.object(walkforward, "map_forked") as forked:
            cuda_preflight("cpu")
        forked.assert_not_called()

    def test_cuda_runs_one_kernel_in_two_forked_workers(self):
        with mock.patch.object(walkforward, "map_forked", return_value=iter([2.0, 2.0])) as forked:
            cuda_preflight("cuda")
        self.assertEqual((forked.call_args.args[2], forked.call_args.kwargs["device"]), (2, "cuda"))

    def test_a_worker_that_cannot_run_a_kernel_is_named_and_a_wrong_sum_is_refused(self):
        with mock.patch.object(walkforward, "map_forked", side_effect=RuntimeError("initialization error")):
            with self.assertRaisesRegex(RuntimeError, "could not run a CUDA kernel.*initialization error"):
                cuda_preflight("cuda")
        with mock.patch.object(walkforward, "map_forked", return_value=iter([2.0, 3.0])):
            with self.assertRaisesRegex(RuntimeError, "wrong sum"):
                cuda_preflight("cuda")

    def test_an_unknown_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"):
            cuda_preflight("tpu")


class CudaDeterminismTests(unittest.TestCase):
    def test_the_float32_matmul_precision_is_restored_not_rounded_up_to_high(self):
        saved = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("medium")
        try:
            with cuda_present(), mock.patch.dict(os.environ, {}):
                with cuda_determinism("cuda"):
                    self.assertEqual(torch.get_float32_matmul_precision(), "highest")
                self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        finally:
            torch.set_float32_matmul_precision(saved)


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
    def fits(self, device, peak, wall=1800.0, **extra):
        base = fit_one(spec(epochs=1), inputs())
        cls = {"device": "cpu", "torch": "t"} if device == "cpu" else {
            "device": "cuda", "gpu_name": "RTX 5090", "cuda": "12.8", "torch": "t", "driver": "570.86"}
        return [base._replace(device=device, peak_device_bytes=peak, wall_seconds=wall,
                              device_class=cls | extra)] * 2

    def test_cpu_timing_names_the_device_class_and_charges_no_gpu_time(self):
        self.assertEqual(device_timing(self.fits("cpu", 0), "cpu", wall_seconds=3600.0),
                         {"device": "cpu", "device_class": {"device": "cpu", "torch": "t"}, "gpu_hours": 0.0})

    def test_cuda_gpu_hours_are_the_run_wall_clock_not_the_sum_of_fit_times(self):
        timing = device_timing(self.fits("cuda", 3 * 2**20), "cuda", wall_seconds=5400.0)   # two 1800 s fits ran together
        self.assertEqual(timing, {
            "device": "cuda", "peak_device_mib_max": 3.0, "gpu_hours": 1.5,
            "device_class": {"device": "cuda", "gpu_name": "RTX 5090", "cuda": "12.8", "torch": "t", "driver": "570.86"}})

    def test_a_result_from_another_device_or_without_gpu_memory_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "ran on 'cpu'"):
            device_timing(self.fits("cpu", 0), "cuda", wall_seconds=1.0)
        with self.assertRaisesRegex(RuntimeError, "peak device memory"):
            device_timing(self.fits("cuda", 0), "cuda", wall_seconds=1.0)
        with self.assertRaisesRegex(RuntimeError, "ran on 'cuda'"):
            device_timing(self.fits("cuda", 1), "cpu", wall_seconds=1.0)

    def test_an_empty_cuda_run_is_refused_and_an_unknown_device_is_a_value_error(self):
        with self.assertRaisesRegex(RuntimeError, "peak device memory"):
            device_timing([], "cuda", wall_seconds=1.0)
        with self.assertRaisesRegex(ValueError, "device"):
            device_timing([], "tpu", wall_seconds=1.0)

    def test_fits_from_two_device_classes_are_refused(self):
        mixed = [self.fits("cuda", 1)[0], self.fits("cuda", 1, driver="575.0")[0]]
        with self.assertRaisesRegex(RuntimeError, "device class"):
            device_timing(mixed, "cuda", wall_seconds=1.0)


class ArtefactDeviceTests(unittest.TestCase):
    def test_the_device_class_is_recorded_outside_the_config_hash(self):
        cpu = fit_one(spec(epochs=1), inputs())
        other = cpu._replace(device_class=cpu.device_class | {"torch": "9.9"})
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first, second = read_fit(self.write(cpu, a)), read_fit(self.write(other, b))
        self.assertEqual(first.record["device_class"], cpu.device_class)
        self.assertEqual(second.record["device_class"]["torch"], "9.9")
        self.assertEqual(first.manifest.config_hash, second.manifest.config_hash)

    def test_one_root_holds_one_device_class(self):
        cpu = fit_one(spec(epochs=1), inputs())
        same_class = fit_one(spec(seed=1, epochs=1), inputs())
        newer_torch = fit_one(spec(seed=2, epochs=1), inputs())._replace(
            device_class=cpu.device_class | {"torch": "9.9"})
        on_gpu = fit_one(spec(seed=3, epochs=1), inputs())._replace(
            device="cuda", peak_device_bytes=1, device_class={"device": "cuda", "gpu_name": "X", "cuda": "12", "torch": "t", "driver": None})
        with tempfile.TemporaryDirectory() as root:
            self.write(cpu, root)
            self.write(same_class, root)
            for other in (newer_torch, on_gpu):
                with self.subTest(other=other.device_class), self.assertRaisesRegex(ValueError, "device class"):
                    self.write(other, root)
            self.assertFalse((Path(root) / "cpi_only" / "arm1" / "h01" / "fold000" / "seed3").exists())

    def test_a_fit_without_a_device_class_naming_its_device_is_refused(self):
        for bad in (None, {"device": "cuda", "torch": "t"}):
            with self.subTest(device_class=bad), tempfile.TemporaryDirectory() as root, \
                    self.assertRaisesRegex(ValueError, "device class"):
                self.write(fit_one(spec(epochs=1), inputs())._replace(device_class=bad), root)

    def test_a_fit_written_before_device_joined_the_identity_says_so(self):
        cpu = fit_one(spec(epochs=1), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            record = json.loads((path / "forecasts.json").read_text())
            del record["identity"]["device"]
            (path / "forecasts.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "missing field `device`.*refit"):
                read_fit(path)

    def test_a_record_without_a_matching_device_class_is_refused(self):
        cpu = fit_one(spec(epochs=1), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            good = json.loads((path / "forecasts.json").read_text())
            for bad in (None, {"device": "cuda"}):
                with self.subTest(device_class=bad):
                    record = dict(good)
                    record.pop("device_class") if bad is None else record.update(device_class=bad)
                    (path / "forecasts.json").write_text(json.dumps(record))
                    with self.assertRaisesRegex(ValueError, "device_class"):
                        read_fit(path)

    def write(self, result, root):
        return write_fit(result, Path(root), code_commit="0" * 40, prereg_hash=prereg_digest(Path(__file__).parents[2]))

    def test_device_is_part_of_the_run_identity(self):
        cpu = fit_one(spec(epochs=1), inputs())
        gpu = cpu._replace(device="cuda", peak_device_bytes=1, device_class={"device": "cuda", "gpu_name": "X", "cuda": "12", "torch": "t", "driver": None})
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            cpu_fit, gpu_fit = read_fit(self.write(cpu, a)), read_fit(self.write(gpu, b))
        self.assertEqual(cpu_fit.record["identity"]["device"], "cpu")
        self.assertEqual(gpu_fit.record["identity"]["device"], "cuda")
        self.assertNotEqual(cpu_fit.manifest.config_hash, gpu_fit.manifest.config_hash)

    def test_gpu_hours_are_wall_time_for_cuda_fits_only(self):
        cpu = fit_one(spec(epochs=1), inputs())
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            on_cpu = read_fit(self.write(cpu._replace(wall_seconds=7200.0), a)).manifest.gpu_hours
            on_gpu = read_fit(self.write(cpu._replace(device="cuda", peak_device_bytes=1, wall_seconds=7200.0, device_class={"device": "cuda", "gpu_name": "X", "cuda": "12", "torch": "t", "driver": None}), b)).manifest.gpu_hours
        self.assertEqual((on_cpu, on_gpu), (0.0, 2.0))

    def test_a_tampered_device_no_longer_reproduces_the_config_hash(self):
        import json
        cpu = fit_one(spec(epochs=1), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            record = json.loads((path / "forecasts.json").read_text())
            record["identity"]["device"] = record["device_class"]["device"] = "cuda"
            (path / "forecasts.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "config_hash"):
                read_fit(path)


if __name__ == "__main__":
    unittest.main()
