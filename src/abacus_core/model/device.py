"""The one CUDA device path both fit entry points share (D-080).

``walkforward.fit_one`` (6a.EXE) and ``fold_fit.fit_one_fold`` (tuning) both open a fit with ``start_fit`` and
close it with ``finish_fit``, so validation runs on the same GPU path as out-of-sample. This module sits below
both because ``walkforward`` imports ``fold_fit`` through ``run_specs``.
"""
from __future__ import annotations

import importlib
import os
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import nn

DEVICES = ("cpu", "cuda")
CUBLAS_CONFIGS = (":4096:8", ":16:8")   # the two workspace settings cuBLAS documents as deterministic


def check_device(device: str) -> None:
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, not {device!r}")


def _nvml_driver_version() -> str | None:
    try:
        nvml = importlib.import_module("pynvml")
    except ImportError:
        return None
    raw_err = getattr(nvml, "NVMLError", RuntimeError)
    nvml_err: type[BaseException] = (
        raw_err if isinstance(raw_err, type) and issubclass(raw_err, BaseException) else RuntimeError
    )
    try:
        nvml.nvmlInit()
        try:
            version = nvml.nvmlSystemGetDriverVersion()
        finally:
            nvml.nvmlShutdown()
        return version.decode() if isinstance(version, bytes) else str(version)
    except (nvml_err, OSError, RuntimeError, AttributeError, UnicodeDecodeError):
        return None


def _driver_version() -> str | None:
    """The NVIDIA driver version from NVML, else from ``nvidia-smi``, else None (neither could be read)."""
    nvml_version = _nvml_driver_version()
    if nvml_version is not None:
        return nvml_version
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True, timeout=30)
        lines = done.stdout.strip().splitlines()
        return lines[0].strip() or None if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def cuda_device_class(gpu_name: str) -> dict[str, str | None]:
    """Build the CUDA device-class mapping for a known ``gpu_name`` without touching CUDA."""
    return {
        "device": "cuda",
        "gpu_name": gpu_name,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "driver": _driver_version(),
    }


def device_class(device: str) -> dict[str, str | None]:
    """What a fit ran on: recorded with every fit, outside any hash, so a root mixing hardware shows (D-080).

    A ``cuda`` class initialises CUDA in the calling process, so a fit calls it in its own worker.
    """
    check_device(device)
    if device == "cpu":
        return {"device": "cpu", "torch": torch.__version__}
    return cuda_device_class(torch.cuda.get_device_name(0))


def require_cuda_ready() -> None:
    """Refuse a CUDA fit unless a GPU is visible and the process is set up for bit-identical refits (PR-19.6)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; run on device='cpu' or on a GPU box")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in CUBLAS_CONFIGS:
        raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG must be one of {CUBLAS_CONFIGS}; cuBLAS is otherwise non-deterministic")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 must be off for matmul and cuDNN; it changes the forecasts")
    if torch.backends.cudnn.benchmark:
        raise RuntimeError("cudnn.benchmark must be off; autotuning picks kernels by timing")


@contextmanager
def cuda_determinism(device: str) -> Iterator[None]:
    """Set the process up for CUDA fits, then put every setting back; a no-op for ``cpu``.

    Call it before starting workers: spawned workers inherit the environment it sets, and
    ``_init_spawned_worker`` copies the flags. ``PYTORCH_NVML_BASED_CUDA_CHECK`` makes ``torch.cuda.is_available``
    ask NVML, so the parent creates no CUDA context of its own; ``tests/gpu`` checks that.
    """
    check_device(device)
    if device == "cpu":
        yield
        return
    names = ("CUBLAS_WORKSPACE_CONFIG", "PYTORCH_NVML_BASED_CUDA_CHECK")
    saved_env = {name: os.environ.get(name) for name in names}
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved_flags = (cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic)
    saved_precision = torch.get_float32_matmul_precision()   # allow_tf32 would round "medium" up to "high"
    os.environ["CUBLAS_WORKSPACE_CONFIG"], os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = ":4096:8", "1"
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = cudnn.benchmark = False
        cudnn.deterministic = True
        require_cuda_ready()
        yield
    finally:
        cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic = saved_flags
        torch.set_float32_matmul_precision(saved_precision)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def start_fit(device: str) -> torch.device:
    """Check ``device``; on CUDA, refuse unless ready and reset the peak-memory counter (which creates the context)."""
    check_device(device)
    target = torch.device(device)
    if target.type == "cuda":
        require_cuda_ready()
        torch.cuda.reset_peak_memory_stats()
    return target


def require_on_gpu(device: str, modules: Sequence[nn.Module]) -> None:
    """On CUDA, refuse a module with a parameter off the GPU. Called right after the move, so a stuck module
    fails with this message rather than a device-mismatch error from the first forward pass."""
    if device == "cuda" and not all(p.device.type == "cuda" for module in modules for p in module.parameters()):
        raise RuntimeError("a model or head parameter is not on the GPU")


def finish_fit(device: str, modules: Sequence[nn.Module]) -> int:
    """Close a fit: 0 on CPU; on CUDA, check every parameter is on the GPU, synchronize, return the peak bytes."""
    if device != "cuda":
        return 0
    require_on_gpu(device, modules)
    torch.cuda.synchronize()                 # the clock must not stop while kernels are still queued
    peak = int(torch.cuda.max_memory_allocated())
    if peak <= 0:
        raise RuntimeError("a CUDA fit allocated no device memory; it did not run on the GPU")
    return peak
