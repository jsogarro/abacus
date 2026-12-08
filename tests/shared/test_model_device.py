"""Device threading for the fit path: the CPU default is unchanged and a CUDA request fails closed.

The CUDA happy path needs a GPU and runs in ``tests/gpu``; here ``torch.cuda`` is mocked, so these
tests pin what is refused and what is left untouched, not what a GPU computes.
"""
import contextlib
import dataclasses
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from _spawn_probe import run_pool_script
from test_model_walkforward import bits, inputs, setUpModule, spec, tearDownModule  # noqa: F401  one thread, deterministic (PR-19.6)

from abacus_core.model import device as device_path
from abacus_core.model import walkforward
from abacus_core.model.artefacts import prereg_digest, read_fit, write_fit
from abacus_core.model.walkforward import (
    cuda_determinism,
    cuda_preflight,
    device_timing,
    fit_one,
    map_forked,
    run_matrix,
)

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
        default, explicit = fit_one(spec(), data), fit_one(spec(), data, device="cpu")
        self.assertEqual(default.losses, explicit.losses)
        self.assertTrue(torch.equal(bits(default.h0), bits(explicit.h0)))
        self.assertEqual((explicit.device, explicit.peak_device_bytes), ("cpu", 0))

    def test_unknown_device_strings_are_rejected(self):
        for device in ("tpu", "gpu", "cuda:0", "CUDA", "", "mps"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "device"):
                fit_one(spec(), inputs(), device=device)
        with self.assertRaisesRegex(ValueError, "device"):
            run_matrix([spec()], lambda key: inputs(), device="tpu")

    def test_run_matrix_forwards_the_device(self):
        with mock.patch.object(walkforward, "fit_one", wraps=fit_one) as fit:
            run_matrix([spec()], lambda key: inputs(), device="cpu")
        self.assertEqual(fit.call_args.kwargs["device"], "cpu")

    def test_run_matrix_forwards_a_non_default_device_to_every_fit(self):
        with mock.patch.object(walkforward, "fit_one", return_value=object()) as fit:
            run_matrix([spec(), spec(seed=1)], lambda key: inputs(), device="cuda")
        self.assertEqual([call.kwargs["device"] for call in fit.call_args_list], ["cuda", "cuda"])

    def test_map_forked_rejects_an_unknown_device_even_with_one_worker(self):
        with self.assertRaisesRegex(ValueError, "device"):
            list(map_forked(lambda x: x, [1], 1, device="tpu"))

    def test_a_cpu_fit_records_its_device_class(self):
        result = fit_one(spec(), inputs())
        self.assertEqual(result.device_class, {"device": "cpu", "torch": torch.__version__})


class DeviceClassTests(unittest.TestCase):
    def test_a_cuda_class_names_the_gpu_cuda_torch_and_driver(self):
        with mock.patch.object(torch.cuda, "get_device_name", return_value="RTX 5090"), \
                mock.patch.object(torch.version, "cuda", "12.8"), \
                mock.patch.object(device_path, "_driver_version", return_value="570.86"):
            self.assertEqual(walkforward.device_class("cuda"), {
                "device": "cuda", "gpu_name": "RTX 5090", "cuda": "12.8", "torch": torch.__version__, "driver": "570.86"})

    def test_the_driver_comes_from_nvml_and_is_none_when_nvml_is_missing(self):
        class Nvml:
            calls = []
            nvmlInit = staticmethod(lambda: Nvml.calls.append("init"))
            nvmlSystemGetDriverVersion = staticmethod(lambda: b"570.86")
            nvmlShutdown = staticmethod(lambda: Nvml.calls.append("shutdown"))

        with mock.patch.object(device_path.importlib, "import_module", return_value=Nvml):
            self.assertEqual(device_path._driver_version(), "570.86")
        self.assertEqual(Nvml.calls, ["init", "shutdown"])
        with mock.patch.object(device_path.importlib, "import_module", side_effect=ImportError):
            self.assertIsNone(device_path._driver_version())

    def test_driver_version_falls_back_from_nvml_error_to_nvidia_smi_and_handles_empty_output(self):
        class FakeNvmlError(Exception):
            pass

        class FailingNvml:
            NVMLError = FakeNvmlError
            nvmlInit = staticmethod(lambda: (_ for _ in ()).throw(FakeNvmlError("no nvml")))
            nvmlShutdown = staticmethod(lambda: None)

        smi_ok = subprocess.CompletedProcess([], 0, "580.12\n", "")
        with (
            mock.patch.object(device_path.importlib, "import_module", return_value=FailingNvml),
            mock.patch.object(device_path.subprocess, "run", return_value=smi_ok),
        ):
            self.assertEqual(device_path._driver_version(), "580.12")

        smi_empty = subprocess.CompletedProcess([], 0, "\n", "")
        with (
            mock.patch.object(device_path.importlib, "import_module", side_effect=ImportError),
            mock.patch.object(device_path.subprocess, "run", return_value=smi_empty),
        ):
            self.assertIsNone(device_path._driver_version())

        with (
            mock.patch.object(device_path.importlib, "import_module", side_effect=ImportError),
            mock.patch.object(device_path.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")),
        ):
            self.assertIsNone(device_path._driver_version())

    def test_driver_version_best_effort_boundary_falls_back_on_import_oserror_init_valueerror_and_smi_unicode(self):
        smi_ok = subprocess.CompletedProcess([], 0, "580.12\n", "")
        with (
            mock.patch.object(device_path.importlib, "import_module", side_effect=OSError("libnvidia-ml.so missing")),
            mock.patch.object(device_path.subprocess, "run", return_value=smi_ok) as run,
        ):
            self.assertEqual(device_path._driver_version(), "580.12")
            self.assertEqual(run.call_count, 1)

        class ValueErrorNvml:
            nvmlInit = staticmethod(lambda: (_ for _ in ()).throw(ValueError("bad nvml state")))
            nvmlShutdown = staticmethod(lambda: None)

        with (
            mock.patch.object(device_path.importlib, "import_module", return_value=ValueErrorNvml),
            mock.patch.object(device_path.subprocess, "run", return_value=smi_ok) as run,
        ):
            self.assertEqual(device_path._driver_version(), "580.12")
            self.assertEqual(run.call_count, 1)

        with (
            mock.patch.object(device_path.importlib, "import_module", side_effect=ImportError),
            mock.patch.object(
                device_path.subprocess,
                "run",
                side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
            ),
        ):
            self.assertIsNone(device_path._driver_version())

    def test_an_unknown_device_has_no_class(self):
        with self.assertRaisesRegex(ValueError, "device"):
            walkforward.device_class("tpu")


class CudaRefusalTests(unittest.TestCase):
    def refused(self, pattern, env=READY, **flags):
        with cuda_present(), backend_flags(**flags), mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(RuntimeError, pattern):
                fit_one(spec(), inputs(), device="cuda")

    def test_cuda_unavailable_raises(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False), mock.patch.dict(os.environ, READY):
            with self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
                fit_one(spec(), inputs(), device="cuda")

    def test_cublas_workspace_config_must_be_set_to_a_deterministic_value(self):
        without = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
        with cuda_present(), backend_flags(), mock.patch.dict(os.environ, without, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CUBLAS_WORKSPACE_CONFIG"):
                fit_one(spec(), inputs(), device="cuda")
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
    def test_map_forked_refuses_cuda_workers_and_leaves_cpu_workers_alone(self):   # #215: run_matrix spawns them
        with self.assertRaisesRegex(RuntimeError, "run_matrix.*spawn"):
            list(map_forked(lambda x: x, [1, 2], 2, device="cuda"))
        self.assertEqual(list(map_forked(lambda x: x, [1, 2], 2)), [1, 2])             # CPU workers are unaffected
        self.assertEqual(list(map_forked(lambda x: x, [1, 2], 1, device="cuda")), [1, 2])   # no fork, no hazard


_SPAWN_SCRIPT = """
import json, sys, torch
sys.path[:0] = json.loads(sys.argv[1])
from abacus_core.model.walkforward import run_matrix
from test_model_walkforward import CASES, JointAdapterTests, bits, inputs, spec
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
joint = JointAdapterTests().joint().data                 # the real joint AR + decomposition head
specs = [spec(c, seed=s, h=6) for c in CASES for s in (0, 1)]
specs += [spec(seed=0, fold_id=f) for f in range(5)]
built, at_result = [], []

def inputs_for(key):                                     # a closure: it must stay in the parent
    built.append(key)
    return joint if key[0] == 6 else inputs(key[0], key[1], arm=key[2])

def rows(results):
    return [[r.losses, [f.value for f in r.forecasts], bits(r.h0).flatten().tolist(),
             [bits(a).flatten().tolist() for a in r.attention], r.inputs_digest, r.seed_record.to_dict(),
             r.head_report is not None] for r in results]

serial = run_matrix(specs, inputs_for)
built.clear()
spawned = run_matrix(specs, inputs_for, workers=2, _start_method="spawn",
                     on_result=lambda r: at_result.append((r.spec, len(built))))
print(json.dumps({"serial": rows(serial), "spawned": rows(spawned), "order": [s == r[0] for s, r in zip(specs, at_result)],
                  "built_at_result": [n for _, n in at_result], "groups": [list(k) for k in built]}))
"""


class SpawnedWorkerTests(unittest.TestCase):
    """The start method CUDA workers use (#215), run for real on the CPU so no GPU is needed."""

    def test_a_spawn_pool_matches_one_worker_bit_for_bit_with_a_closure_and_the_joint_head(self):
        done = subprocess.run([sys.executable, "-c", _SPAWN_SCRIPT, json.dumps(sys.path)], capture_output=True,
                              text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["serial"], out["spawned"])
        self.assertTrue(any(row[6] for row in out["spawned"]))                 # the joint head crossed
        self.assertEqual(len(out["order"]), 9)
        self.assertTrue(all(out["order"]))                                     # on_result in spec order
        self.assertEqual(len(out["groups"]), 6)                                # inputs_for once per group, in the parent
        # At most 2 x workers groups in flight: the g-th group's results land before group g + 4 is built.
        groups_of = [0] * 4 + [1, 2, 3, 4, 5]
        self.assertTrue(all(n <= g + 4 for n, g in zip(out["built_at_result"], groups_of)), out["built_at_result"])
        self.assertIn("run_matrix inputs_for groups=6 seconds=", done.stdout)

    def test_the_spawn_path_refuses_a_main_script_it_would_re_run_in_every_worker(self):
        script = types.ModuleType("__main__")
        script.__file__, script.__spec__ = "/work/notebook/Abacus_Unified_STGNN_FINAL.py", None
        called = []
        with mock.patch.dict(sys.modules, {"__main__": script}):
            for device, start in (("cpu", "spawn"), ("cuda", None)):
                with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "re-run.*__main__"):
                    run_matrix([spec(), spec(seed=1, fold_id=1)], lambda key: called.append(key),
                               workers=2, device=device, _start_method=start)
        self.assertEqual(called, [])

    def test_only_a_main_that_spawn_would_re_run_is_refused(self):
        def main(file=None, spec_name=None):
            module = types.ModuleType("__main__")
            module.__spec__ = types.SimpleNamespace(name=spec_name) if spec_name else None
            if file:
                module.__file__ = file
            return module

        for module, refused in ((main(), False),                                          # python -c, a kernel
                                (main("/usr/lib/unittest/__main__.py", "unittest.__main__"), False),
                                (main("/work/script.py"), True),
                                (main("/work/tool.py", "tool"), True)):
            with self.subTest(file=getattr(module, "__file__", None)), mock.patch.dict(sys.modules, {"__main__": module}):
                self.assertEqual(walkforward._spawn_reruns_main(), refused)

    def test_a_spawned_worker_refuses_settings_or_environment_unlike_the_parent(self):
        settings = walkforward._worker_settings()
        self.assertEqual(settings.deterministic, (True, False))
        self.assertEqual(settings.threads, 1)
        walkforward._init_spawned_worker(settings)                                # this process matches itself
        for name in walkforward.SPAWN_ENV:
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, name):
                walkforward._init_spawned_worker(dataclasses.replace(settings, env={**settings.env, name: "other"}))
        self.assertEqual(walkforward._worker_settings(), settings)


def alive(pid: int) -> bool:
    """Running, not exited: an orphan re-parented to an init that never reaps stays a zombie, which is dead."""
    try:
        os.kill(pid, 0)
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return state != "Z"


def wait_dead(pids: list[int], seconds: float) -> list[int]:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and any(alive(p) for p in pids):
        time.sleep(0.2)
    return [p for p in pids if alive(p)]


class SpawnPoolTests(unittest.TestCase):
    """What a spawned pool is, and how it ends (#215 review: H1, H2, H3, M1, M2, M3)."""

    def test_workers_are_spawned_processes_that_carry_the_parents_thread_count(self):   # H3: fork reports "fork"
        done = run_pool_script("""
torch.set_num_threads(3)
rows = list(walkforward._map_spawned(probe.where, [0, 1, 2, 3], 2))
print(json.dumps({"parent": os.getpid(), "rows": rows}))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual({row[0] for row in out["rows"]}, {"spawn"})
        self.assertTrue(all(row[1] != out["parent"] for row in out["rows"]))
        self.assertEqual({row[2] for row in out["rows"]}, {3})                      # M4: set_num_threads in the initializer

    def test_an_error_in_the_head_group_stops_the_pool_without_waiting_for_the_rest(self):   # H1
        with tempfile.TemporaryDirectory() as log:
            started = time.monotonic()
            done = run_pool_script("""
try:
    list(walkforward._map_spawned(probe.hold, [0, 1, 2, 3], 2))
except RuntimeError as error:
    print("raised", error)
""", env={"SPAWN_PROBE_LOG": log, "SPAWN_PROBE_SLEEP": "40"})
            elapsed = time.monotonic() - started
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            self.assertIn("raised the head fails", done.stdout)
            self.assertLess(elapsed, 30, "the parent waited for the other in-flight groups")
            pids = [int(p.stem) for p in Path(log).glob("*.pid")]
            self.assertTrue(pids)
            self.assertEqual(wait_dead(pids, 10), [])

    def test_closing_the_result_iterator_stops_the_workers(self):                   # H1: generator.close()
        with tempfile.TemporaryDirectory() as log:
            done = run_pool_script("""
batches = walkforward._map_spawned(probe.where_then_hold, [0, 1, 2, 3], 2)
next(batches)
started = time.monotonic()
batches.close()
print("closed in", time.monotonic() - started)
""", env={"SPAWN_PROBE_LOG": log, "SPAWN_PROBE_SLEEP": "40"})
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            self.assertLess(float(done.stdout.split("closed in")[1]), 20, "close waited for the in-flight groups")
            self.assertEqual(wait_dead([int(p.stem) for p in Path(log).glob("*.pid")], 10), [])

    def test_a_consumer_that_raises_leaves_no_worker_alive_even_while_the_traceback_is_kept(self):   # H1
        done = run_pool_script("""
from test_model_walkforward import inputs, spec
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
def boom(result):
    raise OSError("disk full")
kept = None
try:
    walkforward.run_matrix([spec(), spec(seed=1, fold_id=1), spec(seed=2, fold_id=2)],
                           lambda key: inputs(key[0], key[1]), workers=2, on_result=boom, _start_method="spawn")
except OSError as error:
    kept = error                                       # the traceback holds run_matrix's frame
deadline = time.monotonic() + 10
while multiprocessing.active_children() and time.monotonic() < deadline:
    time.sleep(0.2)
print(json.dumps(len(multiprocessing.active_children())))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertEqual(json.loads(done.stdout.strip().splitlines()[-1]), 0)

    def test_workers_die_when_the_parent_is_killed(self):                           # H2
        with tempfile.TemporaryDirectory() as log:
            run_pool_script("""
import signal, threading
def consume():
    list(walkforward._map_spawned(probe.where_then_hold, [1, 2, 3, 4], 2))
threading.Thread(target=consume, daemon=True).start()
while len(list(__import__("pathlib").Path(os.environ["SPAWN_PROBE_LOG"]).glob("*.pid"))) < 2:
    time.sleep(0.2)
os.kill(os.getpid(), signal.SIGKILL)
""", env={"SPAWN_PROBE_LOG": log, "SPAWN_PROBE_SLEEP": "120"})
            pids = [int(p.stem) for p in Path(log).glob("*.pid")]
            self.assertGreaterEqual(len(pids), 2)
            self.assertEqual(wait_dead(pids, 30), [], "orphaned workers outlived the parent")

    def test_a_group_over_its_timeout_stops_the_pool_and_names_the_group(self):    # H2
        with tempfile.TemporaryDirectory() as log:
            done = run_pool_script("""
try:
    list(walkforward._map_spawned(probe.where_then_hold, [1, 2], 2, group_timeout=4, describe=lambda item: f"group {item}"))
except RuntimeError as error:
    print("raised", error)
""", env={"SPAWN_PROBE_LOG": log, "SPAWN_PROBE_SLEEP": "120"})
            self.assertEqual(done.returncode, 0, done.stderr[-3000:])
            self.assertRegex(done.stdout, r"raised group 1 .*within 4 s")
            self.assertEqual(wait_dead([int(p.stem) for p in Path(log).glob("*.pid")], 10), [])

    def test_a_killed_worker_names_the_group_the_parent_was_waiting_for(self):     # L5
        done = run_pool_script("""
walkforward._probe_cuda_spawned = lambda *a, **kw: False
try:
    list(walkforward._map_spawned(probe.die, [7, 8], 2, describe=lambda item: f"group {item}"))
except RuntimeError as error:
    print("raised", error)
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertRegex(done.stdout, r"raised .*group 7")

    def test_a_worker_that_dies_while_the_parent_builds_the_next_inputs_is_named(self):   # final review: submit raised bare
        done = run_pool_script("""
walkforward._probe_cuda_spawned = lambda *a, **kw: False
def lazy():
    yield 7
    yield 8
    time.sleep(8)                                       # the parent is building inputs while the first two workers die
    yield 9
try:
    list(walkforward._map_spawned(probe.die, lazy(), 2, describe=lambda item: f"group {item}"))
except Exception as error:
    print("raised", type(error).__name__, error)
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertRegex(done.stdout, r"raised RuntimeError .*group 7")

    def test_forked_workers_die_when_the_parent_is_killed(self):                    # final review: only spawned ones did
        with tempfile.TemporaryDirectory() as log:
            run_pool_script("""
import signal, threading
def consume():
    list(walkforward.map_forked(probe.where_then_hold, [1, 2, 3, 4], 2))
threading.Thread(target=consume, daemon=True).start()
while len(list(__import__("pathlib").Path(os.environ["SPAWN_PROBE_LOG"]).glob("*.pid"))) < 2:
    time.sleep(0.2)
os.kill(os.getpid(), signal.SIGKILL)
""", env={"SPAWN_PROBE_LOG": log, "SPAWN_PROBE_SLEEP": "120"}, timeout=60)
            pids = [int(p.stem) for p in Path(log).glob("*.pid")]
            self.assertGreaterEqual(len(pids), 2)
            self.assertEqual(wait_dead(pids, 30), [], "orphaned forked workers outlived the parent")

    def test_the_default_group_timeout_is_far_above_a_real_fit(self):              # H2: about 1 s on a GPU, 8 s on a CPU
        self.assertGreaterEqual(walkforward.GROUP_TIMEOUT_SECONDS, 600)

    def test_only_plain_bytes_cross_to_and_from_a_spawned_worker(self):             # D-076: no /dev/shm tensors, no fds
        done = run_pool_script("""
import pickle
from concurrent.futures import ProcessPoolExecutor
sent, received = [], []
submit, unwrap = ProcessPoolExecutor.submit, walkforward._unwrap
def spy_submit(self, fn, *args):
    sent.append(type(args[-1]).__name__)             # (fn, payload): the item is the last argument
    return submit(self, fn, *args)
def spy_unwrap(payload):
    received.append(type(payload).__name__)
    return unwrap(payload)
ProcessPoolExecutor.submit, walkforward._unwrap = spy_submit, spy_unwrap
rows = list(walkforward._map_spawned(probe.where, [torch.ones(3), torch.ones(3)], 2))
direct = walkforward._call_spawned(probe.where, pickle.dumps(0))
print(json.dumps({"sent": sent, "received": received, "direct": type(direct).__name__, "n": len(rows)}))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["sent"], ["bytes", "bytes"])            # the tensor items were pickled to bytes first
        self.assertEqual(out["received"], ["bytes", "bytes"])
        self.assertEqual(out["direct"], "bytes")
        self.assertEqual(out["n"], 2)

    def test_a_worker_exception_arrives_as_itself_or_as_a_faithful_wrapper(self):  # M1
        done = run_pool_script("""
rows = {}
for name, runner in (("spawn", lambda: list(walkforward._map_spawned(probe.raise_for, [item, 99], 2))),
                     ("fork", lambda: list(walkforward.map_forked(probe.raise_for, [item, 99], 2)))):
    for item in (0, 1, 2):
        try:
            runner()
        except Exception as error:
            rows[f"{name}{item}"] = [type(error).__name__, str(error), str(error.__cause__)]
print(json.dumps(rows))
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        rows = json.loads(done.stdout.strip().splitlines()[-1])
        for name in ("spawn", "fork"):
            self.assertEqual(rows[f"{name}0"][0], "WorkerError")
            self.assertIn("TwoArgError: snapshot CSV (master)", rows[f"{name}0"][1])
            self.assertEqual(rows[f"{name}1"][0], "WorkerError")
            self.assertIn("PrefixedError: delivery: late", rows[f"{name}1"][1])
            self.assertNotIn("delivery: delivery", rows[f"{name}1"][1])
            self.assertEqual(rows[f"{name}2"][:2], ["ValueError", "plain"])          # an ordinary exception is itself
            self.assertIn("in raise_for", rows[f"{name}2"][2])                       # and keeps the worker's traceback as its cause

    def test_a_spawn_initializer_failure_is_a_setup_error_not_a_dead_pool(self):    # M2
        done = run_pool_script("""
import dataclasses
real = walkforward._worker_settings
walkforward._worker_settings = lambda: dataclasses.replace(real(), env={**real().env, "PYTHONHASHSEED": "zzz"})
try:
    list(walkforward._map_spawned(probe.where, [0, 1], 2))
except Exception as error:
    print("raised", type(error).__name__, error)
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertRegex(done.stdout, r"raised WorkerSetupError .*PYTHONHASHSEED")

    def test_a_forked_child_may_use_torch_after_the_parent_ran_a_threaded_op(self):   # M3: it used to hang
        done = run_pool_script("""
torch.set_num_threads(4)
torch.ones(300, 300) @ torch.ones(300, 300)             # starts the OpenMP team in the parent
print(json.dumps(list(walkforward.map_forked(lambda i: float((torch.ones(300, 300) @ torch.ones(300, 300)).sum()) + i, [0, 1], 2))))
""", timeout=90)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertEqual(json.loads(done.stdout.strip().splitlines()[-1]), [27000000.0, 27000001.0])


class PreflightTests(unittest.TestCase):
    def test_cpu_runs_nothing(self):
        with mock.patch.object(walkforward, "_map_spawned") as spawned:
            cuda_preflight("cpu")
        spawned.assert_not_called()

    def test_cuda_runs_one_kernel_in_two_spawned_workers(self):
        with mock.patch.object(walkforward, "_map_spawned", return_value=iter([2.0, 2.0])) as spawned:
            cuda_preflight("cuda")
        fn, items, workers = spawned.call_args.args
        self.assertEqual((fn, list(items), workers), (walkforward._cuda_probe, [0, 1], 2))
        self.assertIs(pickle.loads(pickle.dumps(fn)), walkforward._cuda_probe)   # top-level, so spawn can send it

    def test_a_worker_that_cannot_run_a_kernel_is_named_and_a_wrong_sum_is_refused(self):
        with mock.patch.object(walkforward, "_map_spawned", side_effect=RuntimeError("initialization error")):
            with self.assertRaisesRegex(RuntimeError, "could not run a CUDA kernel.*initialization error"):
                cuda_preflight("cuda")
        with mock.patch.object(walkforward, "_map_spawned", return_value=iter([2.0, 3.0])):
            with self.assertRaisesRegex(RuntimeError, "wrong sum"):
                cuda_preflight("cuda")

    def test_a_real_spawn_pool_that_refuses_its_settings_is_not_blamed_on_the_gpu(self):   # M2, no GPU needed
        # The refusal happens before the probe runs, so a CPU box reaches the same path a GPU box would.
        done = run_pool_script("""
import dataclasses
real = walkforward._worker_settings
walkforward._worker_settings = lambda: dataclasses.replace(real(), env={**real().env, "PYTHONHASHSEED": "zzz"})
try:
    walkforward.cuda_preflight("cuda")
except RuntimeError as error:
    print("raised", error)
""")
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertRegex(done.stdout, r"raised a spawned worker could not start: .*PYTHONHASHSEED")
        self.assertNotIn("CUDA kernel", done.stdout)

    def test_an_unknown_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"):
            cuda_preflight("tpu")


class DriverVersionTests(unittest.TestCase):
    def test_nvml_is_read_first_then_nvidia_smi_and_never_a_guess(self):            # the null driver in device_class
        nvml = mock.Mock()
        nvml.nvmlSystemGetDriverVersion.return_value = b"580.1"
        with mock.patch.object(device_path.importlib, "import_module", return_value=nvml):
            self.assertEqual(device_path._driver_version(), "580.1")
        smi = subprocess.CompletedProcess([], 0, stdout="580.178.04\n", stderr="")
        with mock.patch.object(device_path.importlib, "import_module", side_effect=ImportError), \
                mock.patch.object(device_path.subprocess, "run", return_value=smi) as run:
            self.assertEqual(device_path._driver_version(), "580.178.04")
        self.assertIn("nvidia-smi", run.call_args.args[0][0])
        with mock.patch.object(device_path.importlib, "import_module", side_effect=ImportError), \
                mock.patch.object(device_path.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(device_path._driver_version())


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
        base = fit_one(spec(), inputs())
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
        cpu = fit_one(spec(), inputs())
        other = cpu._replace(device_class=cpu.device_class | {"torch": "9.9"})
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first, second = read_fit(self.write(cpu, a), freeze_digest=None), read_fit(self.write(other, b), freeze_digest=None)
        self.assertEqual(first.record["device_class"], cpu.device_class)
        self.assertEqual(second.record["device_class"]["torch"], "9.9")
        self.assertEqual(first.manifest.config_hash, second.manifest.config_hash)

    def test_one_root_holds_one_device_class(self):
        cpu = fit_one(spec(), inputs())
        same_class = fit_one(spec(seed=1), inputs())
        newer_torch = fit_one(spec(seed=2), inputs())._replace(
            device_class=cpu.device_class | {"torch": "9.9"})
        on_gpu = fit_one(spec(seed=3), inputs())._replace(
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
                self.write(fit_one(spec(), inputs())._replace(device_class=bad), root)

    def test_a_fit_written_before_device_joined_the_identity_says_so(self):
        cpu = fit_one(spec(), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            record = json.loads((path / "forecasts.json").read_text())
            del record["identity"]["device"]
            (path / "forecasts.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "missing field `device`.*refit"):
                read_fit(path, freeze_digest=None)

    def test_a_record_without_a_matching_device_class_is_refused(self):
        cpu = fit_one(spec(), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            good = json.loads((path / "forecasts.json").read_text())
            for bad in (None, {"device": "cuda"}):
                with self.subTest(device_class=bad):
                    record = dict(good)
                    record.pop("device_class") if bad is None else record.update(device_class=bad)
                    (path / "forecasts.json").write_text(json.dumps(record))
                    with self.assertRaisesRegex(ValueError, "device_class"):
                        read_fit(path, freeze_digest=None)

    def write(self, result, root):
        return write_fit(result, Path(root), code_commit="0" * 40, prereg_hash=prereg_digest(Path(__file__).parents[2]),
                         freeze_digest=None)

    def test_device_is_part_of_the_run_identity(self):
        cpu = fit_one(spec(), inputs())
        gpu = cpu._replace(device="cuda", peak_device_bytes=1, device_class={"device": "cuda", "gpu_name": "X", "cuda": "12", "torch": "t", "driver": None})
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            cpu_fit, gpu_fit = read_fit(self.write(cpu, a), freeze_digest=None), read_fit(self.write(gpu, b), freeze_digest=None)
        self.assertEqual(cpu_fit.record["identity"]["device"], "cpu")
        self.assertEqual(gpu_fit.record["identity"]["device"], "cuda")
        self.assertNotEqual(cpu_fit.manifest.config_hash, gpu_fit.manifest.config_hash)

    def test_gpu_hours_are_wall_time_for_cuda_fits_only(self):
        cpu = fit_one(spec(), inputs())
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            on_cpu = read_fit(self.write(cpu._replace(wall_seconds=7200.0), a), freeze_digest=None).manifest.gpu_hours
            on_gpu = read_fit(self.write(cpu._replace(device="cuda", peak_device_bytes=1, wall_seconds=7200.0, device_class={"device": "cuda", "gpu_name": "X", "cuda": "12", "torch": "t", "driver": None}), b), freeze_digest=None).manifest.gpu_hours
        self.assertEqual((on_cpu, on_gpu), (0.0, 2.0))

    def test_a_tampered_device_no_longer_reproduces_the_config_hash(self):
        import json
        cpu = fit_one(spec(), inputs())
        with tempfile.TemporaryDirectory() as root:
            path = self.write(cpu, root)
            record = json.loads((path / "forecasts.json").read_text())
            record["identity"]["device"] = record["device_class"]["device"] = "cuda"
            (path / "forecasts.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "config_hash"):
                read_fit(path, freeze_digest=None)


class OneDevicePathTests(unittest.TestCase):
    """``fit_one`` and ``fold_fit.fit_one_fold`` share one device path, ``model/device.py`` (D-080)."""

    @staticmethod
    def fold_args():
        from abacus_core.model.fold_fit import HeadSpec, NeuralSpec
        from abacus_core.tuning.providers import SyntheticProvider
        return (SyntheticProvider().fold_inputs(1, 0),
                dict(head=HeadSpec(3, 12), neural=NeuralSpec(0.003, 16, 0.1, 20), lam=0.2, seed=0))

    def test_fit_one_fold_refuses_unknown_device(self):
        from abacus_core.model.fold_fit import fit_one_fold
        data, kwargs = self.fold_args()
        for device in ("mps", "cuda:0", "CUDA", ""):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "device must be one of"):
                fit_one_fold(data, **kwargs, device=device)

    def test_fit_one_fold_cpu_default_is_the_explicit_cpu_fit(self):
        from abacus_core.model.fold_fit import fit_one_fold
        data, kwargs = self.fold_args()
        result, explicit = fit_one_fold(data, **kwargs), fit_one_fold(data, **kwargs, device="cpu")
        self.assertEqual(result.test_predictions.tobytes(), explicit.test_predictions.tobytes())
        self.assertEqual(list(result.losses), list(explicit.losses))

    def test_both_entry_points_use_one_device_path(self):
        from abacus_core.model import device as device_path
        from abacus_core.model.fold_fit import fit_one_fold
        data, kwargs = self.fold_args()
        with mock.patch.object(device_path, "start_fit", wraps=device_path.start_fit) as start, \
                mock.patch.object(device_path, "finish_fit", wraps=device_path.finish_fit) as finish:
            fit_one(spec(), inputs())
            fit_one_fold(data, **kwargs)
        self.assertEqual([c.args[0] for c in start.call_args_list], ["cpu", "cpu"])
        self.assertEqual([c.args[0] for c in finish.call_args_list], ["cpu", "cpu"])

    def test_the_names_stay_importable_from_walkforward(self):
        from abacus_core.model import device as device_path
        for name in ("DEVICES", "CUBLAS_CONFIGS", "check_device", "require_cuda_ready", "device_class", "cuda_determinism"):
            self.assertIs(getattr(walkforward, name), getattr(device_path, name), name)

    def test_start_fit_on_cuda_requires_readiness_and_resets_peak_stats(self):
        from abacus_core.model import device as device_path
        with mock.patch.object(device_path, "require_cuda_ready") as ready, \
                mock.patch.object(torch.cuda, "reset_peak_memory_stats") as reset:
            self.assertEqual(device_path.start_fit("cuda"), torch.device("cuda"))
        ready.assert_called_once_with()
        reset.assert_called_once_with()

    def test_start_fit_on_cpu_touches_no_cuda_state(self):
        from abacus_core.model import device as device_path
        with mock.patch.object(device_path, "require_cuda_ready") as ready:
            self.assertEqual(device_path.start_fit("cpu"), torch.device("cpu"))
        ready.assert_not_called()
        with self.assertRaisesRegex(ValueError, "device must be one of"):
            device_path.start_fit("mps")

    def test_finish_fit_on_cpu_returns_zero(self):
        from abacus_core.model import device as device_path
        self.assertEqual(device_path.finish_fit("cpu", [torch.nn.Linear(1, 1)]), 0)

    def test_finish_fit_on_cuda_returns_the_peak_and_synchronizes_first(self):
        from abacus_core.model import device as device_path
        calls = []
        module = torch.nn.Linear(1, 1)
        on_gpu = [types.SimpleNamespace(device=torch.device("cuda"))]
        with mock.patch.object(torch.cuda, "synchronize", side_effect=lambda: calls.append("sync")), \
                mock.patch.object(torch.cuda, "max_memory_allocated", side_effect=lambda: calls.append("peak") or 4096), \
                mock.patch.object(module, "parameters", return_value=iter(on_gpu)):
            self.assertEqual(device_path.finish_fit("cuda", [module]), 4096)
        self.assertEqual(calls, ["sync", "peak"])

    def test_finish_fit_on_cuda_refuses_a_parameter_left_on_the_cpu(self):
        from abacus_core.model import device as device_path
        with mock.patch.object(torch.cuda, "synchronize"), mock.patch.object(torch.cuda, "max_memory_allocated", return_value=1):
            with self.assertRaisesRegex(RuntimeError, "not on the GPU"):
                device_path.finish_fit("cuda", [torch.nn.Linear(1, 1)])

    def test_finish_fit_on_cuda_refuses_zero_peak_memory(self):
        from abacus_core.model import device as device_path
        module = torch.nn.Linear(1, 1)
        on_gpu = [types.SimpleNamespace(device=torch.device("cuda"))]
        with mock.patch.object(torch.cuda, "synchronize"), mock.patch.object(torch.cuda, "max_memory_allocated", return_value=0), \
                mock.patch.object(module, "parameters", return_value=iter(on_gpu)):
            with self.assertRaisesRegex(RuntimeError, "allocated no device memory"):
                device_path.finish_fit("cuda", [module])

    def test_runner_passes_device(self):
        from abacus_core.model.fold_fit import fit_one_fold
        from abacus_core.tuning import runner as runner_module
        from abacus_core.tuning.protocol import Cell
        from abacus_core.tuning.providers import SyntheticProvider
        data, kwargs = self.fold_args()
        done = fit_one_fold(data, **kwargs)
        for expected, extra in (("cpu", {}), ("cuda", {"device": "cuda"})):
            runner = runner_module.ProviderStagedRunner(SyntheticProvider(horizons=(1,)), **extra)
            with self.subTest(device=expected), mock.patch.object(runner_module, "fit_one_fold", return_value=done) as fit:
                runner.run(Cell(horizon=1, supervision="cpi_only"), "I-N9", 0, (0,))
            self.assertEqual(fit.call_args.kwargs["device"], expected)


if __name__ == "__main__":
    unittest.main()
