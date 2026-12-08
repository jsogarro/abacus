"""Durable per-job validation records, resume, train_loss, and parent heartbeat (T4)."""
from __future__ import annotations

import errno
import hashlib
import importlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import fields
from pathlib import Path
from unittest import mock

import numpy as np
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.fold_fit import (
    HeadSpec,
    NeuralSpec,
    fit_one_fold,
)
from abacus_core.model.training import TrainingDivergence
from abacus_core.tuning import cli
from abacus_core.tuning.bundle import code_digest, load_bundle, write_bundle
from abacus_core.tuning.freeze import ExpectedContext, FixedPolicy, FreezeVariant
from abacus_core.tuning.job_records import (
    HEARTBEAT_FILENAME,
    JOB_RECORD_SCHEMA,
    CorruptJobRecordError,
    HeartbeatWriter,
    JobRecordStore,
    device_class_string,
    job_identity,
    job_key,
    read_job_record,
    write_job_record,
)
from abacus_core.tuning.power_launch import run_v21_validation
from abacus_core.tuning.power_registry import POWER_SCREEN, SCREEN_POLICY
from abacus_core.tuning.protocol import HORIZONS, VALIDATION_FOLD_IDS, Cell
from abacus_core.tuning.providers import SyntheticProvider, canonical_provider
from abacus_core.tuning.registry import (
    DF_FLOORS,
    HEAD_PROFILES,
    INITIAL_DF_FLOOR,
    NEURAL_PROFILES,
)
from abacus_core.tuning.runner import ProviderStagedRunner
from abacus_core.tuning.search import ResultRecord
from abacus_core.tuning.v2_launch import (
    _dispatch,
    _run_v2_job_with_losses,
    run_v2_validation,
    selection_fingerprint,
)
from abacus_core.tuning.v2_registry import (
    NETWORK_POLICY,
    V2Pass1Setting,
    V2Pass2Setting,
    V2Registry,
    pass1_id,
    pass2_id,
    v2_search_plan,
)

_SHARED_DIR = str(Path(__file__).resolve().parent)
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)

from test_tuning_power_part_b import records_for as power_records_for  # noqa: E402  # sibling test module requires _SHARED_DIR on sys.path
from test_tuning_v2 import (  # noqa: E402  # sibling test module requires _SHARED_DIR on sys.path
    COMMIT,
    FREEZE_ID,
    HEAD,
    MASE,
    PROJECT_ROOT,
    STARTED,
    _launch_binding,
    _tiny_registry,
)

BUNDLE_DIGEST = "a" * 64
CODE_DIGEST = "b" * 64
DEVICE_CLASS = '{"device":"cpu","torch":"2.6.0"}'
_DEFAULT_CELL = Cell(horizon=1, supervision="cpi_only")
_DEFAULT_HEAD = HeadSpec(3, 12)


def _sample_fit_job(
    *,
    cell: Cell = _DEFAULT_CELL,
    config_id: str = "V2B-D1-L03-H08-P00-M00-G30",
    seed: int = 0,
    fold_id: int = 0,
    head: HeadSpec = _DEFAULT_HEAD,
    neural: NeuralSpec | None = None,
    lam: float = 0.0,
    floor: int = 30,
) -> tuple[object, ...]:
    spec = neural or NeuralSpec(
        0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
    )
    return ("fit", None, "cpu", cell, config_id, seed, fold_id, head, spec, lam, floor)


def _sample_checkpoints_job(
    *,
    cell: Cell = _DEFAULT_CELL,
    base_id: str = "V2A-D1-R003-W01",
    seed: int = 0,
    fold_id: int = 0,
    head: HeadSpec = _DEFAULT_HEAD,
    neural: NeuralSpec | None = None,
    lam: float = 0.0,
    floor: int = 30,
    checkpoints: tuple[int, ...] = (20, 40),
) -> tuple[object, ...]:
    spec = neural or NeuralSpec(
        0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
    )
    return (
        "checkpoints", None, "cpu", cell, base_id, seed, fold_id,
        head, spec, lam, floor, checkpoints,
    )


def _sample_record(
    *,
    cell: Cell = _DEFAULT_CELL,
    config_id: str = "V2B-D1-L03-H08-P00-M00-G30",
    seed: int = 0,
    fold_id: int = 0,
    pred: float = 1.25,
) -> ResultRecord:
    return ResultRecord(
        cell=cell,
        config_id=config_id,
        seed=seed,
        folds=(fold_id,),
        predictions=np.array([pred, pred + 0.5], dtype=np.float64),
        labels=np.array([1.0, 2.0], dtype=np.float64),
        mask=np.array([True, True], dtype=np.bool_),
        complete=True,
    )


def _two_checkpoint_registry() -> V2Registry:
    """Tiny registry with 2 checkpoints per Pass 1 fit (E020, E040) and 2 Pass 2 rows."""
    cell = (1, "cpi_only")
    settings = {cell: (HEAD, INITIAL_DF_FLOOR)}
    pass1 = (
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20),
            base_id="V2A-D1-R003-W01",
            rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=20,
        ),
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=40),
            base_id="V2A-D1-R003-W01",
            rgat_layers=1, learning_rate=0.003, weight_decay=0.1, epochs=40,
        ),
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=20),
            base_id="V2A-D1-R010-W01",
            rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=20,
        ),
        V2Pass1Setting(
            candidate_id=pass1_id(rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=40),
            base_id="V2A-D1-R010-W01",
            rgat_layers=1, learning_rate=0.01, weight_decay=0.1, epochs=40,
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


def _v21_tiny_binding(
    root: Path, provider: SyntheticProvider, registry: V2Registry,
) -> dict[str, object]:
    """Power-screen bundle + expected context for a fast real-fit run_v21_validation test."""
    bundle_path = root / "bundle"
    write_bundle(
        provider.canonical_inputs,
        power_records_for(provider.canonical_inputs),
        bundle_path,
        code_commit=COMMIT,
        project_root=PROJECT_ROOT,
        screen=POWER_SCREEN,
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
    expected = ExpectedContext(
        policy=FixedPolicy.approved(),
        registry_digest="cd" * 32,
        plan_digest=v2_search_plan().digest,
        cells=cells,
        heads={row.candidate_id: row for row in HEAD_PROFILES},
        neural={row.candidate_id: row for row in NEURAL_PROFILES},
        df_floors=DF_FLOORS,
        folds=VALIDATION_FOLD_IDS,
        manifests=cli.expected_context(str(expect)).manifests,
        variant=FreezeVariant(
            network="v2",
            network_policy=dict(NETWORK_POLICY),
            screen=POWER_SCREEN,
            screen_policy=dict(SCREEN_POLICY),
        ),
        cell_heads={key: head for key, (head, _floor) in registry.cell_settings.items()},
        v2_pass1_ids={
            horizon: tuple(row.candidate_id for row in rows)
            for horizon, rows in registry.pass1_by_horizon.items()
        },
        v2_pass2_ids={
            key: tuple(row.candidate_id for row in rows)
            for key, rows in registry.pass2_by_cell.items()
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


class JobKeyAndIdentityTests(unittest.TestCase):
    def test_key_depends_on_every_identity_and_context_field(self) -> None:
        base_job = _sample_fit_job()
        base_id = job_identity(
            base_job,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        base_key = job_key(base_id)
        self.assertEqual(len(base_key), 64)

        variants: list[tuple[str, dict[str, object]]] = [
            ("cell_horizon", job_identity(
                _sample_fit_job(cell=Cell(horizon=3, supervision="cpi_only")),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("cell_supervision", job_identity(
                _sample_fit_job(cell=Cell(horizon=1, supervision="forecast_all")),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("config_id", job_identity(
                _sample_fit_job(config_id="V2B-D1-L06-H08-P00-M00-G30"),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("seed", job_identity(
                _sample_fit_job(seed=1),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("fold_id", job_identity(
                _sample_fit_job(fold_id=2),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("head", job_identity(
                _sample_fit_job(head=HeadSpec(1, 6)),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("locked_lr", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.01, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("locked_weight_decay", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=1.0, rgat_layers=1,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("locked_epochs", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.003, 8, 0.0, 80, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("neural_width", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.003, 16, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("neural_dropout", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.003, 8, 0.1, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("neural_lags", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.003, 8, 0.0, 40, network="v2", lags=6, weight_decay=0.1, rgat_layers=1,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("neural_rgat_layers", job_identity(
                _sample_fit_job(neural=NeuralSpec(
                    0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=2,
                )),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("lam", job_identity(
                _sample_fit_job(lam=0.2),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("floor", job_identity(
                _sample_fit_job(floor=15),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("bundle_digest", job_identity(
                base_job,
                bundle_digest="c" * 64, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
            ("code_digest", job_identity(
                base_job,
                bundle_digest=BUNDLE_DIGEST, code_digest="d" * 64, device_class=DEVICE_CLASS,
            )),
            ("device_class", job_identity(
                base_job,
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST,
                device_class='{"device":"cuda","gpu_name":"RTX 5090"}',
            )),
            ("kind_checkpoints", job_identity(
                _sample_checkpoints_job(base_id="V2B-D1-L03-H08-P00-M00-G30"),
                bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )),
        ]
        for label, variant_id in variants:
            with self.subTest(changed=label):
                self.assertNotEqual(job_key(variant_id), base_key)

        cp1 = job_key(job_identity(
            _sample_checkpoints_job(checkpoints=(20, 40)),
            bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        ))
        cp2 = job_key(job_identity(
            _sample_checkpoints_job(checkpoints=(20, 60)),
            bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        ))
        self.assertNotEqual(cp1, cp2)

    def test_device_class_string_cpu_and_cuda_avoids_parent_cuda_init(self) -> None:
        import torch

        cpu_text = device_class_string("cpu")
        parsed = json.loads(cpu_text)
        self.assertEqual(parsed, {"device": "cpu", "torch": torch.__version__})

        with mock.patch(
            "abacus_core.tuning.job_records._nvml_gpu_name", return_value="NVIDIA GeForce RTX 5090",
        ), mock.patch(
            "abacus_core.model.device._driver_version", return_value="570.86",
        ), mock.patch.object(
            torch.cuda, "get_device_name", side_effect=AssertionError("parent initialized CUDA"),
        ):
            cuda_text = device_class_string("cuda")
        cuda_parsed = json.loads(cuda_text)
        self.assertEqual(cuda_parsed["device"], "cuda")
        self.assertEqual(cuda_parsed["gpu_name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(cuda_parsed["driver"], "570.86")
        self.assertNotEqual(cpu_text, cuda_text)

    def test_device_class_uses_abacus_worker_gpus_model_not_gpu0(self) -> None:
        import torch

        real_import = importlib.import_module

        def no_pynvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                raise ImportError("no pynvml")
            return real_import(name, package)

        smi_output = (
            "0, GPU-0000, NVIDIA A100\n"
            "1, GPU-1111, NVIDIA GeForce RTX 5090\n"
            "2, GPU-2222, NVIDIA A100\n"
            "3, GPU-3333, NVIDIA GeForce RTX 5090\n"
        )
        fake_done = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout=smi_output, stderr="",
        )
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "ABACUS_WORKER_GPUS")}
        env["ABACUS_WORKER_GPUS"] = "1,3"
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("abacus_core.tuning.job_records.subprocess.run", return_value=fake_done) as run_smi, \
                mock.patch("abacus_core.model.device._driver_version", return_value="570.86"), \
                mock.patch.object(torch.cuda, "get_device_name", side_effect=AssertionError("parent CUDA init")), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=no_pynvml):
            parsed = json.loads(device_class_string("cuda"))
        self.assertEqual(parsed["gpu_name"], "NVIDIA GeForce RTX 5090")
        self.assertIn("--query-gpu=index,uuid,name", run_smi.call_args.args[0])

    def test_device_class_refuses_mixed_models_in_abacus_worker_gpus(self) -> None:
        real_import = importlib.import_module

        def no_pynvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                raise ImportError("no pynvml")
            return real_import(name, package)

        smi_output = (
            "0, GPU-0000, NVIDIA A100\n"
            "1, GPU-1111, NVIDIA GeForce RTX 5090\n"
        )
        fake_done = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout=smi_output, stderr="",
        )
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "ABACUS_WORKER_GPUS")}
        env["ABACUS_WORKER_GPUS"] = "0,1"

        # Via nvidia-smi fallback
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("abacus_core.tuning.job_records.subprocess.run", return_value=fake_done), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=no_pynvml), \
                self.assertRaisesRegex(ContractViolation, "mixed GPU models"):
            device_class_string("cuda")

        # Via NVML
        class FakeNvml:
            class NVMLError(Exception):
                pass

            @staticmethod
            def nvmlInit() -> None:
                return None

            @staticmethod
            def nvmlShutdown() -> None:
                return None

            @staticmethod
            def nvmlDeviceGetHandleByIndex(index: int) -> int:
                return index

            @staticmethod
            def nvmlDeviceGetName(handle: int) -> bytes:
                return b"NVIDIA A100" if handle == 0 else b"NVIDIA GeForce RTX 5090"

        def with_fake_nvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                return FakeNvml
            return real_import(name, package)

        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=with_fake_nvml), \
                self.assertRaisesRegex(ContractViolation, "mixed GPU models"):
            device_class_string("cuda")

    def test_device_class_matches_uuid_via_nvidia_smi_and_refuses_unknown_uuid(self) -> None:
        real_import = importlib.import_module

        def no_pynvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                raise ImportError("no pynvml")
            return real_import(name, package)

        smi_output = (
            "0, GPU-0000, NVIDIA A100\n"
            "2, GPU-2222, NVIDIA GeForce RTX 5090\n"
        )
        fake_done = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout=smi_output, stderr="",
        )
        base_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "ABACUS_WORKER_GPUS")
        }
        with mock.patch.dict(os.environ, {**base_env, "CUDA_VISIBLE_DEVICES": "GPU-2222"}, clear=True), \
                mock.patch("abacus_core.tuning.job_records.subprocess.run", return_value=fake_done), \
                mock.patch("abacus_core.model.device._driver_version", return_value="570.86"), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=no_pynvml):
            parsed = json.loads(device_class_string("cuda"))
        self.assertEqual(parsed["gpu_name"], "NVIDIA GeForce RTX 5090")

        with mock.patch.dict(os.environ, {**base_env, "CUDA_VISIBLE_DEVICES": "GPU-unknown"}, clear=True), \
                mock.patch("abacus_core.tuning.job_records.subprocess.run", return_value=fake_done), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=no_pynvml), \
                self.assertRaises(ContractViolation):
            device_class_string("cuda")

    def test_device_class_refuses_missing_gpu_id_in_abacus_worker_gpus(self) -> None:
        real_import = importlib.import_module

        def no_pynvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                raise ImportError("no pynvml")
            return real_import(name, package)

        fake_done = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="0, GPU-0000, NVIDIA GeForce RTX 5090\n", stderr="",
        )
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "ABACUS_WORKER_GPUS")}
        env["ABACUS_WORKER_GPUS"] = "0,1"
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("abacus_core.tuning.job_records.subprocess.run", return_value=fake_done), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=no_pynvml), \
                self.assertRaisesRegex(ContractViolation, "'1'"):
            device_class_string("cuda")

    def test_device_class_refuses_when_nvml_and_nvidia_smi_fail_without_calling_torch_cuda(self) -> None:
        import torch

        real_import = importlib.import_module

        def no_pynvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                raise ImportError("no pynvml")
            return real_import(name, package)

        base_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "ABACUS_WORKER_GPUS")
        }
        with mock.patch.dict(os.environ, base_env, clear=True), \
                mock.patch("abacus_core.tuning.job_records.subprocess.run", side_effect=FileNotFoundError), \
                mock.patch.object(torch.cuda, "get_device_name", side_effect=AssertionError("parent CUDA init")), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=no_pynvml), \
                self.assertRaises(ContractViolation):
            device_class_string("cuda")

    def test_device_class_does_not_swallow_unexpected_exceptions(self) -> None:
        real_import = importlib.import_module

        class BrokenNvml:
            class NVMLError(Exception):
                pass

            @staticmethod
            def nvmlInit() -> None:
                raise RuntimeError("unexpected programming bug")

        def with_broken_nvml(name: str, package: str | None = None) -> object:
            if name == "pynvml":
                return BrokenNvml
            return real_import(name, package)

        base_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "ABACUS_WORKER_GPUS")
        }
        with mock.patch.dict(os.environ, base_env, clear=True), \
                mock.patch("abacus_core.tuning.job_records.importlib.import_module", side_effect=with_broken_nvml), \
                self.assertRaisesRegex(RuntimeError, "unexpected programming bug"):
            device_class_string("cuda")

    def test_device_class_string_uses_shared_cuda_device_class_helper(self) -> None:
        from abacus_core.model.device import cuda_device_class

        with mock.patch(
            "abacus_core.tuning.job_records._nvml_gpu_name", return_value="NVIDIA GeForce RTX 5090",
        ), mock.patch(
            "abacus_core.model.device._driver_version", return_value="570.86",
        ):
            expected = cuda_device_class("NVIDIA GeForce RTX 5090")
            actual = json.loads(device_class_string("cuda"))
        self.assertEqual(actual, expected)

        sentinel = {"device": "cuda", "gpu_name": "SENTINEL", "cuda": "12.8", "torch": "2.6", "driver": "570"}
        with mock.patch(
            "abacus_core.tuning.job_records._nvml_gpu_name", return_value="NVIDIA GeForce RTX 5090",
        ), mock.patch(
            "abacus_core.model.device.cuda_device_class", return_value=sentinel,
        ) as shared_helper:
            parsed = json.loads(device_class_string("cuda"))
        shared_helper.assert_called_once_with("NVIDIA GeForce RTX 5090")
        self.assertEqual(parsed, sentinel)


class JobRecordPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.record_dir = Path(temporary.name) / "records"

    def test_write_and_read_roundtrip_fit_and_checkpoints(self) -> None:
        fit_job = _sample_fit_job()
        fit_id = job_identity(
            fit_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        )
        fit_key = job_key(fit_id)
        rec = _sample_record()
        losses = np.array([1.2, 0.9, 0.7], dtype=np.float64)
        written = write_job_record(self.record_dir, fit_key, fit_id, rec, losses)
        self.assertEqual(written, self.record_dir / f"{fit_key}.pkl")

        loaded = read_job_record(written, expected_key=fit_key, expected_identity=fit_id)
        self.assertEqual(loaded.key, fit_key)
        self.assertEqual(loaded.identity, fit_id)
        self.assertIsInstance(loaded.result, ResultRecord)
        assert isinstance(loaded.result, ResultRecord)
        np.testing.assert_array_equal(loaded.result.predictions, rec.predictions)
        np.testing.assert_array_equal(loaded.train_loss, losses)
        self.assertEqual(len(loaded.payload_sha256), 64)

        cp_job = _sample_checkpoints_job(checkpoints=(20, 40))
        cp_id = job_identity(
            cp_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        )
        cp_key = job_key(cp_id)
        cp_records = (
            _sample_record(config_id="V2A-D1-R003-W01-E020", pred=0.5),
            _sample_record(config_id="V2A-D1-R003-W01-E040", pred=0.25),
        )
        cp_losses = np.linspace(2.0, 0.5, 40, dtype=np.float64)
        cp_path = write_job_record(self.record_dir, cp_key, cp_id, cp_records, cp_losses)
        cp_loaded = read_job_record(cp_path, expected_key=cp_key, expected_identity=cp_id)
        assert isinstance(cp_loaded.result, tuple)
        self.assertEqual(len(cp_loaded.result), 2)
        self.assertEqual([r.config_id for r in cp_loaded.result], [
            "V2A-D1-R003-W01-E020", "V2A-D1-R003-W01-E040",
        ])
        np.testing.assert_array_equal(cp_loaded.train_loss, cp_losses)

    def test_second_write_to_existing_key_is_noop_when_verified_and_raises_on_mismatch_or_corrupt(
        self,
    ) -> None:
        job = _sample_fit_job()
        identity = job_identity(
            job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        )
        key = job_key(identity)
        path = write_job_record(
            self.record_dir, key, identity, _sample_record(pred=1.0), np.array([0.5], dtype=np.float64),
        )
        original_bytes = path.read_bytes()

        # Verified existing record with the same identity -> idempotent no-op, bytes unchanged.
        again = write_job_record(
            self.record_dir, key, identity, _sample_record(pred=9.0), np.array([0.5], dtype=np.float64),
        )
        self.assertEqual(again, path)
        self.assertEqual(path.read_bytes(), original_bytes)

        # Existing file carrying a different valid identity -> raises ContractViolation.
        other_job = _sample_fit_job(seed=1)
        other_id = job_identity(
            other_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        )
        other_key = job_key(other_id)
        other_path = write_job_record(
            self.record_dir, other_key, other_id, _sample_record(seed=1), np.array([0.5], dtype=np.float64),
        )
        path.write_bytes(other_path.read_bytes())
        mismatch_bytes = path.read_bytes()
        with self.assertRaises(ContractViolation):
            write_job_record(
                self.record_dir, key, identity, _sample_record(pred=1.0), np.array([0.5], dtype=np.float64),
            )
        self.assertEqual(path.read_bytes(), mismatch_bytes)

        # Existing corrupt/torn file -> raises CorruptJobRecordError and does not overwrite.
        corrupt_bytes = b"\x80\x05corrupt-bytes"
        path.write_bytes(corrupt_bytes)
        with self.assertRaises(CorruptJobRecordError):
            write_job_record(
                self.record_dir, key, identity, _sample_record(pred=1.0), np.array([0.5], dtype=np.float64),
            )
        self.assertEqual(path.read_bytes(), corrupt_bytes)

    def test_torn_file_is_deleted_and_refitted(self) -> None:
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        job = _sample_fit_job()
        identity = store.identity_for(job)
        key = job_key(identity)
        self.record_dir.mkdir(parents=True, exist_ok=True)
        torn_path = self.record_dir / f"{key}.pkl"
        torn_path.write_bytes(b"\x80\x05corrupted-truncated-bytes")

        with self.assertRaises(CorruptJobRecordError):
            read_job_record(torn_path, expected_key=key, expected_identity=identity)

        true_record = _sample_record(pred=3.25)
        true_loss = np.array([1.0, 0.5], dtype=np.float64)
        calls: list[object] = []

        def fake_worker(item: tuple[object, ...]) -> tuple[object, np.ndarray]:
            calls.append(item)
            return true_record, true_loss

        with mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=fake_worker):
            out = _dispatch([job], workers=1, progress="Pass 2 h=1 cpi_only", record_store=store)

        self.assertEqual(len(calls), 1)
        assert isinstance(out[0], ResultRecord)
        np.testing.assert_array_equal(out[0].predictions, true_record.predictions)
        reloaded = read_job_record(torn_path, expected_key=key, expected_identity=identity)
        assert isinstance(reloaded.result, ResultRecord)
        np.testing.assert_array_equal(reloaded.result.predictions, true_record.predictions)

    def test_transient_os_error_propagates_and_keeps_valid_record(self) -> None:
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        job = _sample_fit_job()
        identity = store.identity_for(job)
        key = job_key(identity)
        path = write_job_record(
            self.record_dir,
            key,
            identity,
            _sample_record(pred=4.5),
            np.array([1.0, 0.5], dtype=np.float64),
        )
        original_bytes = path.read_bytes()

        with mock.patch.object(
            Path, "read_bytes", side_effect=OSError(errno.EIO, os.strerror(errno.EIO)),
        ):
            with self.assertRaises(OSError) as read_ctx:
                read_job_record(path, expected_key=key, expected_identity=identity)
            self.assertEqual(read_ctx.exception.errno, errno.EIO)

            with self.assertRaises(OSError) as load_ctx:
                store.load_or_prune(key, identity)
            self.assertEqual(load_ctx.exception.errno, errno.EIO)

            with (
                mock.patch(
                    "abacus_core.tuning.v2_launch._run_v2_job_with_losses",
                    side_effect=AssertionError("must not refit after transient read OSError"),
                ),
                self.assertRaises(OSError) as dispatch_ctx,
            ):
                _dispatch([job], workers=1, progress="Pass 2 h=1 cpi_only", record_store=store)
            self.assertEqual(dispatch_ctx.exception.errno, errno.EIO)

        self.assertTrue(path.is_file())
        self.assertEqual(path.read_bytes(), original_bytes)
        reloaded = read_job_record(path, expected_key=key, expected_identity=identity)
        assert isinstance(reloaded.result, ResultRecord)
        np.testing.assert_array_equal(reloaded.result.predictions, _sample_record(pred=4.5).predictions)

    def test_hash_mismatch_is_deleted_and_refitted(self) -> None:
        """Mutation guard: dropping the SHA-256 check lets altered payload survive without refit."""
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        job = _sample_fit_job()
        identity = store.identity_for(job)
        key = job_key(identity)
        path = write_job_record(
            self.record_dir,
            key,
            identity,
            _sample_record(pred=2.0),
            np.array([0.8, 0.4], dtype=np.float64),
        )
        # Replace inner payload with an altered ResultRecord while keeping the old SHA-256.
        envelope = pickle.loads(path.read_bytes())  # noqa: S301  # test mutates a locally written record pickle
        altered_payload = pickle.dumps(
            {
                "schema": JOB_RECORD_SCHEMA,
                "identity": identity,
                "result": _sample_record(pred=999.0),
                "train_loss": np.array([0.8, 0.4], dtype=np.float64),
                "mps": False,
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        envelope["payload"] = altered_payload
        path.write_bytes(pickle.dumps(envelope, protocol=pickle.HIGHEST_PROTOCOL))

        with self.assertRaises(CorruptJobRecordError):
            read_job_record(path, expected_key=key, expected_identity=identity)

        refit_record = _sample_record(pred=2.0)
        calls: list[object] = []

        def fake_worker(item: tuple[object, ...]) -> tuple[object, np.ndarray]:
            calls.append(item)
            return refit_record, np.array([0.8, 0.4], dtype=np.float64)

        with mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=fake_worker):
            out = _dispatch([job], workers=1, progress="Pass 2 h=1 cpi_only", record_store=store)

        self.assertEqual(len(calls), 1)
        assert isinstance(out[0], ResultRecord)
        np.testing.assert_array_equal(out[0].predictions, refit_record.predictions)

    def test_tampered_identity_raises_contract_violation(self) -> None:
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        job_a = _sample_fit_job(seed=0)
        job_b = _sample_fit_job(seed=1)
        id_a = store.identity_for(job_a)
        id_b = store.identity_for(job_b)
        key_a = job_key(id_a)
        key_b = job_key(id_b)

        # Case 1: another job's valid, hash-verified file copied onto key_a's slot.
        path_b = write_job_record(
            self.record_dir, key_b, id_b, _sample_record(seed=1), np.array([0.5], dtype=np.float64),
        )
        path_a = self.record_dir / f"{key_a}.pkl"
        path_a.write_bytes(path_b.read_bytes())

        with (
            mock.patch(
                "abacus_core.tuning.v2_launch._run_v2_job_with_losses",
                side_effect=AssertionError("must not silently refit tampered identity"),
            ),
            self.assertRaises(ContractViolation),
        ):
            _dispatch([job_a], workers=1, progress="Pass 2 h=1 cpi_only", record_store=store)
        self.assertTrue(path_a.exists())

        # Case 2: file whose embedded identity was modified and validly re-hashed.
        tampered_id = dict(id_a)
        tampered_id["fold_id"] = 99
        payload = pickle.dumps(
            {
                "schema": JOB_RECORD_SCHEMA,
                "identity": tampered_id,
                "result": _sample_record(seed=0),
                "train_loss": np.array([0.5], dtype=np.float64),
                "mps": False,
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        envelope = {
            "schema": JOB_RECORD_SCHEMA,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "payload": payload,
        }
        path_a.write_bytes(pickle.dumps(envelope, protocol=pickle.HIGHEST_PROTOCOL))
        with self.assertRaises(ContractViolation):
            read_job_record(path_a, expected_key=key_a, expected_identity=id_a)

    def test_writes_per_result_before_loop_finishes(self) -> None:
        """Mutation guard: batching writes after the loop leaves 0 files when job 3 crashes."""
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        jobs = [_sample_fit_job(seed=s) for s in (0, 1, 2)]
        keys = [job_key(store.identity_for(job)) for job in jobs]
        seen = 0

        def crashing_worker(item: tuple[object, ...]) -> tuple[object, np.ndarray]:
            nonlocal seen
            seed = int(item[5])  # type: ignore[arg-type]
            if seen == 2:
                # Before the 3rd job even fails, the first 2 must ALREADY be on disk.
                self.assertTrue((self.record_dir / f"{keys[0]}.pkl").is_file())
                self.assertTrue((self.record_dir / f"{keys[1]}.pkl").is_file())
                raise RuntimeError("simulated mid-cell crash")
            seen += 1
            return _sample_record(seed=seed, pred=float(seed)), np.array([1.0], dtype=np.float64)

        with (
            mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=crashing_worker),
            self.assertRaisesRegex(RuntimeError, "simulated mid-cell crash"),
        ):
            _dispatch(jobs, workers=1, progress="Pass 2 h=1 cpi_only", record_store=store)

        self.assertTrue((self.record_dir / f"{keys[0]}.pkl").is_file())
        self.assertTrue((self.record_dir / f"{keys[1]}.pkl").is_file())
        self.assertFalse((self.record_dir / f"{keys[2]}.pkl").exists())

    def test_pilot_job_is_not_recorded(self) -> None:
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        with mock.patch("abacus_core.tuning.v2_launch._run_v2_job", return_value=1.5) as run_pilot:
            out = _dispatch([("pilot", None, "cpu", None, 20)], workers=1, record_store=store)
        self.assertEqual(out, [1.5])
        run_pilot.assert_called_once()
        self.assertFalse(self.record_dir.exists())

    def test_save_error_closes_spawned_outcome_generator_immediately(self) -> None:
        store = JobRecordStore(
            self.record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        jobs = [_sample_fit_job(seed=s) for s in (0, 1)]
        closed: list[bool] = []
        kept: list[object] = []

        def fake_outcomes():  # type: ignore[no-untyped-def]
            try:
                for seed in (0, 1):
                    yield _sample_record(seed=seed), np.array([1.0], dtype=np.float64)
            finally:
                closed.append(True)

        def fake_map_spawned(*_args: object, **_kwargs: object) -> object:
            gen = fake_outcomes()
            kept.append(gen)  # Keep a strong ref so GC cannot close the generator.
            return gen

        with mock.patch("abacus_core.model.walkforward._map_spawned", side_effect=fake_map_spawned), \
                mock.patch.object(store, "save", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            _dispatch(jobs, workers=2, progress="Pass 2 h=1 cpi_only", record_store=store)

        self.assertEqual(closed, [True])
        self.assertEqual(len(kept), 1)

    def test_record_carries_mps_flag_outside_key_and_identity(self) -> None:
        job = _sample_fit_job()
        base_env = {
            k: v for k, v in os.environ.items()
            if k not in ("ABACUS_MPS_PIPE_PREFIX", "ABACUS_WORKER_GPUS", "CUDA_MPS_PIPE_DIRECTORY")
        }
        mps_dir = self.record_dir / "mps"
        direct_mps_dir = self.record_dir / "direct-mps"
        plain_dir = self.record_dir / "plain"

        with mock.patch.dict(
            os.environ,
            {**base_env, "ABACUS_MPS_PIPE_PREFIX": "/run/nvidia-mps-", "ABACUS_WORKER_GPUS": "0,1"},
            clear=True,
        ):
            mps_store = JobRecordStore(
                mps_dir, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )
            mps_id = mps_store.identity_for(job)
            mps_key = job_key(mps_id)
            mps_path = mps_store.save(mps_key, mps_id, _sample_record(), np.array([0.5], dtype=np.float64))

        with mock.patch.dict(
            os.environ,
            {**base_env, "CUDA_MPS_PIPE_DIRECTORY": "/run/nvidia-mps-0"},
            clear=True,
        ):
            direct_store = JobRecordStore(
                direct_mps_dir, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )
            direct_id = direct_store.identity_for(job)
            direct_key = job_key(direct_id)
            direct_path = direct_store.save(
                direct_key, direct_id, _sample_record(), np.array([0.5], dtype=np.float64),
            )

        with mock.patch.dict(os.environ, base_env, clear=True):
            plain_store = JobRecordStore(
                plain_dir, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
            )
            plain_id = plain_store.identity_for(job)
            plain_key = job_key(plain_id)
            plain_path = plain_store.save(
                plain_key, plain_id, _sample_record(), np.array([0.5], dtype=np.float64),
            )

        # Key and identity are identical regardless of MPS (D-111).
        self.assertEqual(mps_key, plain_key)
        self.assertEqual(direct_key, plain_key)
        self.assertEqual(mps_id, plain_id)
        self.assertNotIn("mps", mps_id)

        # Audit flag reads back True under MPS env and False otherwise.
        self.assertTrue(read_job_record(mps_path).mps)
        self.assertTrue(read_job_record(direct_path).mps)
        self.assertFalse(read_job_record(plain_path).mps)

    def test_write_job_record_and_job_identity_accept_huge_ints(self) -> None:
        huge = 10**4300
        job = _sample_fit_job()
        identity = job_identity(
            job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        )
        key = job_key(identity)
        path = write_job_record(
            self.record_dir,
            key,
            identity,
            _sample_record(),
            np.array([0.5], dtype=np.float64),
            worker_pid=huge,
            gpu_index=huge,
        )
        loaded = read_job_record(path, expected_key=key, expected_identity=identity)
        self.assertEqual(loaded.worker_pid, huge)
        self.assertEqual(loaded.gpu_index, huge)

        ckpt_job = _sample_checkpoints_job(checkpoints=(huge,))
        ckpt_identity = job_identity(
            ckpt_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS,
        )
        self.assertEqual(ckpt_identity["checkpoints"], [huge])


class RunnerTrainLossTests(unittest.TestCase):
    def test_run_spec_and_run_checkpoints_train_loss_matches_fold_fit_exactly(self) -> None:
        self.assertNotIn("train_loss", {f.name for f in fields(ResultRecord)})

        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        runner = ProviderStagedRunner(provider=provider, device="cpu")
        cell = Cell(horizon=1, supervision="cpi_only")
        head = HeadSpec(HEAD.short_lag_count, HEAD.volatility_window)
        neural = NeuralSpec(
            0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
        )
        inputs = provider.fold_inputs(1, 0, INITIAL_DF_FLOOR)

        direct_fit = fit_one_fold(inputs, head=head, neural=neural, lam=0.0, seed=0, device="cpu")
        default_rec = runner.run_spec(
            cell, "V2B-D1-L03-H08-P00-M00-G30", 0, (0,),
            head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
        )
        self.assertIsInstance(default_rec, ResultRecord)
        rec, loss_arr = runner.run_spec(
            cell, "V2B-D1-L03-H08-P00-M00-G30", 0, (0,),
            head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
            with_losses=True,
        )
        self.assertEqual(loss_arr.dtype, np.float64)
        np.testing.assert_array_equal(loss_arr, np.asarray(direct_fit.losses, dtype=np.float64))
        np.testing.assert_array_equal(rec.predictions, default_rec.predictions)

        direct_cp = fit_one_fold(
            inputs, head=head, neural=neural, lam=0.0, seed=0, device="cpu",
            checkpoints=(20, 40),
        )
        default_cps = runner.run_checkpoints(
            cell, "V2A-D1-R003-W01", 0, (0,),
            head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
            checkpoints=(20, 40),
        )
        self.assertIsInstance(default_cps, tuple)
        cps, cp_losses = runner.run_checkpoints(
            cell, "V2A-D1-R003-W01", 0, (0,),
            head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
            checkpoints=(20, 40),
            with_losses=True,
        )
        self.assertEqual(cp_losses.dtype, np.float64)
        np.testing.assert_array_equal(cp_losses, np.asarray(direct_cp.losses, dtype=np.float64))
        self.assertEqual(len(cps), 2)
        for a, b in zip(cps, default_cps, strict=True):
            np.testing.assert_array_equal(a.predictions, b.predictions)

    def test_diverged_fit_stores_partial_train_loss_history(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        runner = ProviderStagedRunner(provider=provider, device="cpu")
        cell = Cell(horizon=1, supervision="cpi_only")
        head = HeadSpec(HEAD.short_lag_count, HEAD.volatility_window)
        neural = NeuralSpec(
            0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
        )
        partial = (1.5, 1.2, 0.9, 0.7)

        def diverge(*_args: object, **_kwargs: object) -> list[float]:
            raise TrainingDivergence("non-finite training loss", 5, partial)

        with mock.patch("abacus_core.model.fold_fit.fit_fixed_epochs", side_effect=diverge):
            rec, spec_loss = runner.run_spec(
                cell, "V2B-D1-L03-H08-P00-M00-G30", 0, (0,),
                head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
                with_losses=True,
            )
            cps, cp_loss = runner.run_checkpoints(
                cell, "V2A-D1-R003-W01", 0, (0,),
                head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
                checkpoints=(20, 40),
                with_losses=True,
            )

        self.assertFalse(rec.complete)
        np.testing.assert_array_equal(spec_loss, np.asarray(partial, dtype=np.float64))
        self.assertTrue(all(not item.complete for item in cps))
        np.testing.assert_array_equal(cp_loss, np.asarray(partial, dtype=np.float64))

    def test_plain_floating_point_error_with_losses_returns_empty_loss_array(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        runner = ProviderStagedRunner(provider=provider, device="cpu")
        cell = Cell(horizon=1, supervision="cpi_only")
        head = HeadSpec(HEAD.short_lag_count, HEAD.volatility_window)
        neural = NeuralSpec(
            0.003, 8, 0.0, 40, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
        )

        with mock.patch(
            "abacus_core.tuning.runner.fit_one_fold",
            side_effect=FloatingPointError("non-finite scalar"),
        ):
            rec, loss_arr = runner.run_spec(
                cell, "V2B-D1-L03-H08-P00-M00-G30", 0, (0,),
                head=head, neural=neural, lam=0.0, floor=INITIAL_DF_FLOOR,
                with_losses=True,
            )

        self.assertFalse(rec.complete)
        self.assertEqual(rec.predictions.shape, (0,))
        self.assertEqual(loss_arr.dtype, np.float64)
        self.assertEqual(loss_arr.shape, (0,))


class HeartbeatTests(unittest.TestCase):
    def test_heartbeat_written_at_cell_start_end_and_throttled_to_30s(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        record_dir = Path(temporary.name) / "records"
        now = [100.0]

        writer = HeartbeatWriter(
            record_dir,
            interval_seconds=30.0,
            monotonic=lambda: now[0],
            utc_now=lambda: f"2026-12-07T00:00:{int(now[0]) - 100:02d}Z",
        )
        hb_path = record_dir / HEARTBEAT_FILENAME

        def snapshot() -> dict[str, object]:
            return json.loads(hb_path.read_text(encoding="utf-8"))

        writer.cell_start(cell="Pass 1 h=1", done=2, total=5)
        s1 = snapshot()
        self.assertEqual(s1["cell"], "Pass 1 h=1")
        self.assertEqual(s1["done"], 2)
        self.assertEqual(s1["total"], 5)
        self.assertEqual(s1["cumulative_done"], 2)
        self.assertIsInstance(s1["pid"], int)
        self.assertEqual(s1["utc_time"], "2026-12-07T00:00:00Z")

        # 10s later (< 30s): should NOT rewrite.
        now[0] = 110.0
        writer.job_done(cell="Pass 1 h=1", done=3, total=5)
        self.assertEqual(snapshot()["done"], 2)
        self.assertEqual(writer.cumulative_done, 3)

        # 30s after cell_start: SHOULD rewrite.
        now[0] = 130.0
        writer.job_done(cell="Pass 1 h=1", done=4, total=5)
        s2 = snapshot()
        self.assertEqual(s2["done"], 4)
        self.assertEqual(s2["cumulative_done"], 4)
        self.assertEqual(s2["utc_time"], "2026-12-07T00:00:30Z")

        # 5s later (< 30s): cell_end MUST write regardless of interval.
        now[0] = 135.0
        writer.job_done(cell="Pass 1 h=1", done=5, total=5)
        self.assertEqual(snapshot()["done"], 4)
        writer.cell_end(cell="Pass 1 h=1", done=5, total=5)
        s3 = snapshot()
        self.assertEqual(s3["done"], 5)
        self.assertEqual(s3["cumulative_done"], 5)

        now[0] = 136.0
        writer.cell_start(cell="Pass 2 h=1 cpi_only", done=1, total=3)
        s4 = snapshot()
        self.assertEqual(s4["cell"], "Pass 2 h=1 cpi_only")
        self.assertEqual(s4["done"], 1)
        self.assertEqual(s4["total"], 3)
        self.assertEqual(s4["cumulative_done"], 6)


class EndToEndValidationResumeTests(unittest.TestCase):
    def test_record_dir_none_and_record_dir_produce_identical_bytes(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)

        none_root = root / "none"
        rec_root = root / "recorded"
        record_dir = root / "records"

        b_none = _launch_binding(none_root, provider, registry)
        b_rec = _launch_binding(rec_root, provider, registry)

        sel_none = run_v2_validation(
            registry, workers=1, device="cpu", pass1_epochs=20, checkpoints=(20,),
            **b_none,
        )
        sel_rec = run_v2_validation(
            registry, workers=1, device="cpu", pass1_epochs=20, checkpoints=(20,),
            record_dir=record_dir,
            **b_rec,
        )

        self.assertEqual(selection_fingerprint(sel_none), selection_fingerprint(sel_rec))
        for filename in ("selection.json", "selection.json.sha256", "freeze.json"):
            self.assertEqual(
                (none_root / filename).read_bytes(),
                (rec_root / filename).read_bytes(),
                f"{filename} bytes differ between record_dir=None and record_dir set",
            )
        self.assertNotIn("train_loss", (rec_root / "selection.json").read_text(encoding="utf-8"))
        self.assertNotIn("train_loss", (rec_root / "freeze.json").read_text(encoding="utf-8"))

        # Heartbeat is written and parseable.
        hb = json.loads((record_dir / HEARTBEAT_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(hb["cell"], "Pass 2 h=1 cpi_only")
        self.assertEqual(hb["done"], hb["total"])
        self.assertEqual(hb["cumulative_done"], 9)

        # Every persisted .pkl verifies and has non-empty float64 train_loss.
        pkl_files = sorted(record_dir.glob("*.pkl"))
        self.assertEqual(len(pkl_files), 9)  # 6 Pass 1 + 3 Pass 2 (held CPI row reused)
        for pkl in pkl_files:
            rec = read_job_record(pkl)
            self.assertEqual(rec.train_loss.dtype, np.float64)
            self.assertEqual(rec.train_loss.shape, (20,))

    def test_v2_kill_after_k_jobs_then_resume_matches_uninterrupted_and_recovers_all_checkpoints(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
        registry = _two_checkpoint_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)

        full_root = root / "full"
        resume_root = root / "resume"
        record_dir = root / "records"

        full_binding = _launch_binding(full_root, provider, registry)
        sel_full = run_v2_validation(
            registry, workers=1, device="cpu", pass1_epochs=40, checkpoints=(20, 40),
            record_dir=root / "records-full",
            **full_binding,
        )

        # Pass 1 has 2 base_ids x 3 seeds x 1 fold = 6 jobs (each produces 2 checkpoints in 1 file).
        # Pass 2 has 1 non-held row x 3 seeds x 1 fold = 3 jobs. Total = 9 jobs.
        resume_binding = _launch_binding(resume_root, provider, registry)
        ran_before_crash = 0

        def crash_on_fifth(job: tuple[object, ...]) -> tuple[object, np.ndarray]:
            nonlocal ran_before_crash
            if ran_before_crash == 4:
                raise RuntimeError("simulated kill after 4 jobs")
            ran_before_crash += 1
            return _run_v2_job_with_losses(job)

        with (
            mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=crash_on_fifth),
            self.assertRaisesRegex(RuntimeError, "simulated kill"),
        ):
            run_v2_validation(
                registry, workers=1, device="cpu", pass1_epochs=40, checkpoints=(20, 40),
                record_dir=record_dir,
                **resume_binding,
            )

        # Exactly 4 Pass 1 files written before crash, each holding BOTH E020 and E040 checkpoints.
        partial_files = sorted(record_dir.glob("*.pkl"))
        self.assertEqual(len(partial_files), 4)
        for pkl in partial_files:
            loaded = read_job_record(pkl)
            assert isinstance(loaded.result, tuple)
            self.assertEqual(len(loaded.result), 2)
            self.assertEqual([r.config_id[-4:] for r in loaded.result], ["E020", "E040"])
            self.assertEqual(loaded.train_loss.shape, (40,))
        self.assertFalse((resume_root / "selection.json").exists())

        # Resume with the same record_dir: must skip the 4 completed jobs and fit only the remaining 5.
        ran_on_resume = 0

        def count_resume(job: tuple[object, ...]) -> tuple[object, np.ndarray]:
            nonlocal ran_on_resume
            ran_on_resume += 1
            return _run_v2_job_with_losses(job)

        with mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=count_resume):
            sel_resumed = run_v2_validation(
                registry, workers=1, device="cpu", pass1_epochs=40, checkpoints=(20, 40),
                record_dir=record_dir,
                **resume_binding,
            )

        self.assertEqual(ran_on_resume, 5)
        self.assertEqual(selection_fingerprint(sel_full), selection_fingerprint(sel_resumed))
        for filename in ("selection.json", "selection.json.sha256", "freeze.json"):
            self.assertEqual(
                (full_root / filename).read_bytes(),
                (resume_root / filename).read_bytes(),
                f"{filename} bytes differ after resume",
            )

    def test_v21_kill_during_floor_cross_then_resume_matches_uninterrupted(self) -> None:
        provider = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)

        full_root = root / "v21-full"
        resume_root = root / "v21-resume"
        record_dir = root / "v21-records"

        full_binding = _v21_tiny_binding(full_root, provider, registry)
        resume_binding = _v21_tiny_binding(resume_root, provider, registry)
        full_provider = canonical_provider(full_binding["bundle"].inputs)  # type: ignore[attr-defined]
        resume_provider = canonical_provider(resume_binding["bundle"].inputs)  # type: ignore[attr-defined]

        # Pass 1 = 6 jobs, Pass 2 = 3 jobs, floor-cross = 2 floors x 3 seeds x 1 fold = 6 jobs -> 15 total.
        with mock.patch("abacus_core.tuning.power_launch.V2_MAX_EPOCHS", 20), \
                mock.patch("abacus_core.tuning.power_launch.V2_EPOCH_CHECKPOINTS", (20,)):
            run_v21_validation(
                full_provider, registry, workers=1, device="cpu",
                record_dir=root / "v21-records-full",
                **full_binding,
            )

            ran_first = 0

            def crash_in_floor_cross(job: tuple[object, ...]) -> tuple[object, np.ndarray]:
                nonlocal ran_first
                if ran_first == 11:  # 6 Pass 1 + 3 Pass 2 + 2 of 6 floor-cross jobs
                    raise RuntimeError("simulated kill in floor-cross")
                ran_first += 1
                return _run_v2_job_with_losses(job)

            with (
                mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=crash_in_floor_cross),
                self.assertRaisesRegex(RuntimeError, "simulated kill in floor-cross"),
            ):
                run_v21_validation(
                    resume_provider, registry, workers=1, device="cpu",
                    record_dir=record_dir,
                    **resume_binding,
                )

            self.assertEqual(len(list(record_dir.glob("*.pkl"))), 11)

            ran_resume = 0

            def count_resume(job: tuple[object, ...]) -> tuple[object, np.ndarray]:
                nonlocal ran_resume
                ran_resume += 1
                return _run_v2_job_with_losses(job)

            with mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=count_resume):
                run_v21_validation(
                    resume_provider, registry, workers=1, device="cpu",
                    record_dir=record_dir,
                    **resume_binding,
                )

        self.assertEqual(ran_resume, 4)  # only the 4 unfinished floor-cross jobs ran
        for filename in ("selection.json", "selection.json.sha256", "freeze.json"):
            self.assertEqual(
                (full_root / filename).read_bytes(),
                (resume_root / filename).read_bytes(),
                f"v2.1 {filename} bytes differ after floor-cross resume",
            )
        hb = json.loads((record_dir / HEARTBEAT_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(hb["cell"], "v2.1 floor-cross h=1 cpi_only")
        self.assertEqual(hb["done"], 6)
        self.assertEqual(hb["total"], 6)
        self.assertEqual(hb["cumulative_done"], 15)

    def test_v21_refuses_record_dir_when_provider_is_not_bundles_canonical_provider(self) -> None:
        provider = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        other_provider = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        binding = _v21_tiny_binding(root, provider, registry)

        for label, bad_provider in (
            ("synthetic_provider", provider),
            ("other_canonical_provider", canonical_provider(other_provider.canonical_inputs)),
        ):
            with self.subTest(provider=label):
                with (
                    mock.patch(
                        "abacus_core.tuning.power_launch._run_v2_search",
                        side_effect=AssertionError("must not fit with mismatched provider"),
                    ),
                    self.assertRaisesRegex(ContractViolation, "canonical provider"),
                ):
                    run_v21_validation(
                        bad_provider, registry, workers=1, device="cpu",
                        record_dir=root / f"records-{label}",
                        **binding,
                    )
                self.assertFalse((root / f"records-{label}").exists())

    def test_v21_refuses_existing_output_destinations_before_any_fit(self) -> None:
        from abacus_core.tuning.freeze_build import selection_receipt_path

        provider = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)

        for label in ("selection", "receipt", "freeze", "dangling_symlink"):
            with self.subTest(destination=label):
                case_root = root / label
                case_root.mkdir(parents=True, exist_ok=True)
                binding = _v21_tiny_binding(case_root, provider, registry)
                sel_path = Path(str(binding["selection_path"]))
                frz_path = Path(str(binding["freeze_path"]))
                if label == "selection":
                    sel_path.write_text("{}", encoding="utf-8")
                elif label == "receipt":
                    selection_receipt_path(sel_path).write_text("existing", encoding="utf-8")
                elif label == "freeze":
                    frz_path.write_text("{}", encoding="utf-8")
                else:
                    frz_path.symlink_to(case_root / "nonexistent-target.json")

                fit_calls: list[object] = []

                def fail_if_fitted(
                    *args: object,
                    _calls: list[object] = fit_calls,
                    **kwargs: object,
                ) -> object:
                    _calls.append((args, kwargs))
                    raise AssertionError("run_v21_validation started fitting despite existing destination")

                with (
                    mock.patch("abacus_core.tuning.v2_launch._run_v2_job", side_effect=fail_if_fitted),
                    mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=fail_if_fitted),
                    self.assertRaisesRegex(ContractViolation, "already exists"),
                ):
                    run_v21_validation(provider, registry, workers=1, device="cpu", **binding)
                self.assertEqual(len(fit_calls), 0)

    def test_v21_creates_missing_output_parent_directories_before_fitting(self) -> None:
        from abacus_core.tuning.freeze_build import selection_receipt_path
        from abacus_core.tuning.v2_launch import _run_v2_search as real_run_v2_search

        provider = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        registry = _tiny_registry()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        binding = _v21_tiny_binding(root, provider, registry)
        sel_path = root / "missing-sel-parent" / "nested" / "selection.json"
        frz_path = root / "missing-frz-parent" / "nested" / "freeze.json"
        binding["selection_path"] = sel_path
        binding["freeze_path"] = frz_path
        self.assertFalse(sel_path.parent.exists())
        self.assertFalse(frz_path.parent.exists())

        parents_before_fit: list[tuple[bool, bool]] = []

        def check_parents_then_run(*args: object, **kwargs: object) -> object:
            parents_before_fit.append((sel_path.parent.is_dir(), frz_path.parent.is_dir()))
            return real_run_v2_search(*args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch("abacus_core.tuning.power_launch.V2_MAX_EPOCHS", 20),
            mock.patch("abacus_core.tuning.power_launch.V2_EPOCH_CHECKPOINTS", (20,)),
            mock.patch("abacus_core.tuning.power_launch._run_v2_search", side_effect=check_parents_then_run),
        ):
            run_v21_validation(provider, registry, workers=1, device="cpu", **binding)

        self.assertEqual(parents_before_fit, [(True, True)])
        self.assertTrue(sel_path.is_file())
        self.assertTrue(selection_receipt_path(sel_path).is_file())
        self.assertTrue(frz_path.is_file())

    def test_foreign_code_digest_bundle_or_device_refits_without_reuse(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        record_dir = Path(temporary.name) / "records"
        job = _sample_fit_job()

        base_store = JobRecordStore(
            record_dir,
            bundle_digest=BUNDLE_DIGEST,
            code_digest=CODE_DIGEST,
            device_class=DEVICE_CLASS,
        )
        calls = 0

        def fake_worker(item: tuple[object, ...]) -> tuple[object, np.ndarray]:
            nonlocal calls
            calls += 1
            return _sample_record(pred=float(calls)), np.array([1.0], dtype=np.float64)

        with mock.patch("abacus_core.tuning.v2_launch._run_v2_job_with_losses", side_effect=fake_worker):
            _dispatch([job], workers=1, record_store=base_store)
            self.assertEqual(calls, 1)

            # Exact same context -> cache hit (0 new calls).
            _dispatch([job], workers=1, record_store=base_store)
            self.assertEqual(calls, 1)

            # Foreign code_digest -> different key -> refit!
            foreign_code = JobRecordStore(
                record_dir,
                bundle_digest=BUNDLE_DIGEST,
                code_digest="f" * 64,
                device_class=DEVICE_CLASS,
            )
            _dispatch([job], workers=1, record_store=foreign_code)
            self.assertEqual(calls, 2)

            # Foreign bundle_digest -> different key -> refit!
            foreign_bundle = JobRecordStore(
                record_dir,
                bundle_digest="e" * 64,
                code_digest=CODE_DIGEST,
                device_class=DEVICE_CLASS,
            )
            _dispatch([job], workers=1, record_store=foreign_bundle)
            self.assertEqual(calls, 3)

            # Foreign device_class -> different key -> refit!
            foreign_device = JobRecordStore(
                record_dir,
                bundle_digest=BUNDLE_DIGEST,
                code_digest=CODE_DIGEST,
                device_class='{"device":"cuda","gpu_name":"RTX 5090"}',
            )
            _dispatch([job], workers=1, record_store=foreign_device)
            self.assertEqual(calls, 4)

        self.assertEqual(len(list(record_dir.glob("*.pkl"))), 4)

    def test_spawned_workers_with_record_dir_matches_serial_none(self) -> None:
        script = r"""
import importlib.util, json, sys, tempfile
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
spec = importlib.util.spec_from_file_location("v2_launch_tests", sys.argv[2])
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
from abacus_core.tuning.providers import SyntheticProvider, canonical_provider
from abacus_core.tuning.v2_launch import run_v2_validation
provider = SyntheticProvider(horizons=(1,), folds_per_horizon=1)
registry = harness._tiny_registry()
root = Path(tempfile.mkdtemp())
b1 = harness._launch_binding(root / "serial", provider, registry)
b2 = harness._launch_binding(root / "spawned", provider, registry)
run_v2_validation(registry, workers=1, device="cpu", pass1_epochs=20, checkpoints=(20,), **b1)
run_v2_validation(
    registry, workers=2, device="cpu", pass1_epochs=20, checkpoints=(20,),
    record_dir=root / "records", **b2,
)
same = {
    name: (root / "serial" / name).read_bytes() == (root / "spawned" / name).read_bytes()
    for name in ("selection.json", "selection.json.sha256", "freeze.json")
}
print(json.dumps({"same": same, "files": len(list((root / "records").glob("*.pkl")))}))
"""
        done = subprocess.run(
            [sys.executable, "-c", script, json.dumps(sys.path), str(Path(__file__).with_name("test_tuning_v2.py"))],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["same"], {
            "selection.json": True,
            "selection.json.sha256": True,
            "freeze.json": True,
        })
        self.assertEqual(out["files"], 9)


class CliRecordDirTests(unittest.TestCase):
    def test_cli_parses_record_dir_default_none_and_explicit_path(self) -> None:
        parser = cli.build_parser()
        base_argv = [
            "run-v2-validation",
            "--inputs", "bundle",
            "--v1-freeze", "v1.json",
            "--expect", "expect.json",
            "--mase-reference", "mase.json",
            "--selection", "selection.json",
            "--freeze-out", "freeze.json",
            "--freeze-id", "v2.1",
            "--device", "cpu",
        ]
        default_args = parser.parse_args(base_argv)
        self.assertIsNone(default_args.record_dir)

        with_dir = parser.parse_args([*base_argv, "--record-dir", "/run/abacus-records"])
        self.assertEqual(with_dir.record_dir, "/run/abacus-records")

    def test_cli_threads_record_dir_to_v2_and_v21_launchers(self) -> None:
        fake_bundle = mock.Mock()
        fake_v1 = mock.Mock(cells=())
        fake_selection = mock.Mock(development_run=True)

        common_argv = [
            "run-v2-validation",
            "--inputs", "bundle",
            "--v1-freeze", "v1.json",
            "--expect", "expect.json",
            "--mase-reference", "mase.json",
            "--selection", "selection.json",
            "--freeze-out", "freeze.json",
            "--freeze-id", "v2.1",
            "--device", "cpu",
            "--record-dir", "/run/my-records",
        ]

        clean_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("abacus_core.tuning.bundle.load_bundle", return_value=fake_bundle), \
                mock.patch("abacus_core.tuning.cli._load_mase", return_value=MASE), \
                mock.patch("abacus_core.tuning.freeze.load_frozen", return_value=fake_v1), \
                mock.patch("abacus_core.tuning.v2_registry.cell_settings_from_v1_cells", return_value={}), \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="reg"), \
                mock.patch("abacus_core.tuning.cli.expected_context", return_value="exp"), \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation", return_value=fake_selection) as v2_run, \
                redirect_stdout(io.StringIO()):
            rc = cli.main(common_argv)
        self.assertEqual(rc, 0)
        self.assertEqual(v2_run.call_args.kwargs["record_dir"], "/run/my-records")

        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("abacus_core.tuning.bundle.load_bundle", return_value=fake_bundle), \
                mock.patch("abacus_core.tuning.cli._load_mase", return_value=MASE), \
                mock.patch("abacus_core.tuning.freeze.load_frozen", return_value=fake_v1), \
                mock.patch("abacus_core.tuning.v2_registry.cell_settings_from_v1_cells", return_value={}), \
                mock.patch("abacus_core.tuning.power_registry.build_v21_registry", return_value="reg21"), \
                mock.patch("abacus_core.tuning.cli.expected_context", return_value="exp21"), \
                mock.patch("abacus_core.tuning.providers.canonical_provider", return_value="prov"), \
                mock.patch("abacus_core.tuning.power_launch.run_v21_validation") as v21_run, \
                redirect_stdout(io.StringIO()):
            rc = cli.main([*common_argv, "--screen", "power", "--seconds-per-fit", "1.0"])
        self.assertEqual(rc, 0)
        self.assertEqual(v21_run.call_args.kwargs["record_dir"], "/run/my-records")

    def test_cli_threads_benchmark_root_flag_and_env_to_plain_v2_launcher(self) -> None:
        fake_bundle = mock.Mock()
        sentinel_benchmarks = (mock.Mock(name="bench_row"),)
        fake_v1 = mock.Mock(cells=(), benchmarks=sentinel_benchmarks)
        fake_selection = mock.Mock(development_run=True)
        clean_env = {k: v for k, v in os.environ.items() if k != "ABACUS_BENCH_ROOT"}
        base_argv = [
            "run-v2-validation",
            "--inputs", "bundle",
            "--v1-freeze", "v1.json",
            "--expect", "expect.json",
            "--mase-reference", "mase.json",
            "--selection", "selection.json",
            "--freeze-out", "freeze.json",
            "--freeze-id", "v2",
            "--device", "cpu",
        ]

        # 1. Explicit --benchmark-root flag reaches run_v2_validation(benchmarks=...).
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("abacus_core.tuning.bundle.load_bundle", return_value=fake_bundle), \
                mock.patch("abacus_core.recorded_benchmarks.validation_target_digest", return_value="d" * 64), \
                mock.patch(
                    "abacus_core.recorded_benchmarks.load_recorded_benchmark_freeze",
                    return_value=sentinel_benchmarks,
                ) as load_bench, \
                mock.patch("abacus_core.tuning.cli._load_mase", return_value=MASE), \
                mock.patch("abacus_core.tuning.freeze.load_frozen", return_value=fake_v1), \
                mock.patch("abacus_core.tuning.v2_registry.cell_settings_from_v1_cells", return_value={}), \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="reg"), \
                mock.patch("abacus_core.tuning.cli.expected_context", return_value="exp"), \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation", return_value=fake_selection) as v2_run, \
                redirect_stdout(io.StringIO()):
            rc = cli.main([*base_argv, "--benchmark-root", "/run/bench-flag"])
        self.assertEqual(rc, 0)
        load_bench.assert_called_once_with(
            Path("/run/bench-flag"),
            target_digest="d" * 64,
            tuning_freeze=fake_v1,
            periods=("validation",),
        )
        self.assertEqual(v2_run.call_args.kwargs["benchmarks"], sentinel_benchmarks)

        # 2. ABACUS_BENCH_ROOT env var reaches run_v2_validation(benchmarks=...).
        with mock.patch.dict(os.environ, {**clean_env, "ABACUS_BENCH_ROOT": "/run/bench-env"}, clear=True), \
                mock.patch("abacus_core.tuning.bundle.load_bundle", return_value=fake_bundle), \
                mock.patch("abacus_core.recorded_benchmarks.validation_target_digest", return_value="e" * 64), \
                mock.patch(
                    "abacus_core.recorded_benchmarks.load_recorded_benchmark_freeze",
                    return_value=sentinel_benchmarks,
                ) as load_bench, \
                mock.patch("abacus_core.tuning.cli._load_mase", return_value=MASE), \
                mock.patch("abacus_core.tuning.freeze.load_frozen", return_value=fake_v1), \
                mock.patch("abacus_core.tuning.v2_registry.cell_settings_from_v1_cells", return_value={}), \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="reg"), \
                mock.patch("abacus_core.tuning.cli.expected_context", return_value="exp"), \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation", return_value=fake_selection) as v2_run, \
                redirect_stdout(io.StringIO()):
            rc = cli.main(base_argv)
        self.assertEqual(rc, 0)
        load_bench.assert_called_once_with(
            Path("/run/bench-env"),
            target_digest="e" * 64,
            tuning_freeze=fake_v1,
            periods=("validation",),
        )
        self.assertEqual(v2_run.call_args.kwargs["benchmarks"], sentinel_benchmarks)

        # 3. Neither flag nor env -> benchmarks=().
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("abacus_core.tuning.bundle.load_bundle", return_value=fake_bundle), \
                mock.patch("abacus_core.tuning.cli._load_mase", return_value=MASE), \
                mock.patch("abacus_core.tuning.freeze.load_frozen", return_value=fake_v1), \
                mock.patch("abacus_core.tuning.v2_registry.cell_settings_from_v1_cells", return_value={}), \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="reg"), \
                mock.patch("abacus_core.tuning.cli.expected_context", return_value="exp"), \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation", return_value=fake_selection) as v2_run, \
                redirect_stdout(io.StringIO()):
            rc = cli.main(base_argv)
        self.assertEqual(rc, 0)
        self.assertEqual(v2_run.call_args.kwargs["benchmarks"], ())

    def test_benchmarks_for_validation_passes_validation_only_period(self) -> None:
        from abacus_core.recorded_benchmarks import RecordedBenchmarkError
        from abacus_core.tuning.freeze import BenchmarkFreeze

        fake_row = BenchmarkFreeze(
            benchmark_id="sarima",
            horizon=1,
            status="selected",
            candidate_id="S1",
            detail="order=(1,0,0)",
            results_digest="1" * 64,
        )
        fake_v1 = mock.MagicMock(benchmarks=(fake_row,))
        fake_bundle = mock.MagicMock()

        def validation_only_loader(_root: Path, *, periods: tuple[str, ...], **_kwargs: object) -> object:
            if "test" in periods:
                raise RecordedBenchmarkError("missing benchmarks-test panel")
            return mock.MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            val_only_root = Path(tmp) / "val-only-bench"
            (val_only_root / "panels" / "benchmarks-validation").mkdir(parents=True)
            full_root = Path(tmp) / "full-bench"
            (full_root / "panels" / "benchmarks-validation").mkdir(parents=True)
            (full_root / "panels" / "benchmarks-test").mkdir(parents=True)

            with mock.patch("abacus_core.recorded_benchmarks.validation_target_digest", return_value="d" * 64), \
                    mock.patch("abacus_core.recorded_benchmarks.read_benchmark_freeze", return_value=mock.MagicMock(digest="f" * 64, configs={})), \
                    mock.patch("abacus_core.recorded_benchmarks.benchmark_status_from_harness", return_value=[fake_row.to_dict()]), \
                    mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks", side_effect=validation_only_loader) as load_panels:
                rows = cli._benchmarks_for_validation(str(val_only_root), fake_bundle, fake_v1)
                self.assertEqual(rows, (fake_row,))
                self.assertEqual(load_panels.call_args.kwargs["periods"], ("validation",))

                # When panels/benchmarks-test exists, both periods are verified so altered test panels and freeze mismatches are refused.
                with self.assertRaisesRegex(RecordedBenchmarkError, "missing benchmarks-test panel"):
                    cli._benchmarks_for_validation(str(full_root), fake_bundle, fake_v1)
                self.assertEqual(load_panels.call_args.kwargs["periods"], ("validation", "test"))


if __name__ == "__main__":
    unittest.main()
