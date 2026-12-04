"""Amendment A Wave A-prime: dedicated paired synthetic runner and provenance manifest.

Runs OLS-start, trained head-only (production ``decoder_zero=True``), full ST-GNN, and finite-sample
OLS oracle on one shared ``Fold`` per ``(condition, seed)`` using the frozen ``d066_synthetic``
generator. Never invokes the historical reproduction runner or writes to ``reproduction.csv`` /
``manifest.json``. No real dataset or empirical verification file is read.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_synthetic as syn  # noqa: E402

BASELINE_GENERATOR_SHA256 = "dc5428bc9caa2eed3c0375369b74b98a1333aad023abd5ace04f093ac8ba0c18"
PAIRED_KINDS = ("noise", "signal", "strong")
DEFAULT_PAIRED_CSV = syn.PROJECT / "verification" / "d066-leakdown" / "paired.csv"
DEFAULT_PAIRED_MANIFEST = syn.PROJECT / "verification" / "d066-leakdown" / "paired-manifest.json"
DEFAULT_PAIRED_PREDICTIONS = syn.PROJECT / "verification" / "d066-leakdown" / "paired-predictions.npz"
DEFAULT_TEST_PATH = syn.PROJECT / "tests" / "tooling" / "test_d066_leakdown.py"
_MIN_RECOVERABLE_SEEDS = 5
_PROTECTED_HISTORICAL = frozenset({
    (syn.PROJECT / "verification" / "d066-leakdown" / "reproduction.csv").resolve(),
    (syn.PROJECT / "verification" / "d066-leakdown" / "manifest.json").resolve(),
})

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_PLACEHOLDERS = frozenset({"", "tbd", "todo", "unknown", "none", "n/a", "na", "placeholder", "dummy"})
_PRED_KEYS = ("y_test", "pred_ols_start", "pred_head_only", "pred_full", "pred_oracle")


def _check_non_placeholder(name: str, value: str) -> str:
    cleaned = value.strip()
    if cleaned.lower() in _PLACEHOLDERS:
        raise ValueError(f"{name} must be a verified non-empty, non-placeholder value")
    return cleaned


def _check_hex64(name: str, value: str) -> str:
    cleaned = _check_non_placeholder(name, value)
    if not _HEX64_RE.match(cleaned):
        raise ValueError(f"{name} must be a 64-char lowercase hex SHA-256, got {value!r}")
    return cleaned


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_source_hashes() -> dict[str, str]:
    model_dir = syn.PROJECT / "src" / "abacus_core" / "model"
    return {
        str(p.relative_to(syn.PROJECT).as_posix()): _file_sha256(p)
        for p in sorted(model_dir.rglob("*.py"))
    }


@dataclass(frozen=True)
class PairedProvenance:
    base_commit: str
    head_commit: str
    code_commit: str
    image_id: str
    plan_file: Path
    plan_sha256: str
    expected_generator_sha256: str
    expected_runner_sha256: str
    expected_test_sha256: str
    image: str = "abacus-v5-contract-check"

    def __post_init__(self) -> None:
        base = _check_non_placeholder("base_commit", self.base_commit)
        if not _COMMIT_RE.match(base):
            raise ValueError(f"base_commit must be a 7-40 char lowercase hex git SHA, got {self.base_commit!r}")
        head = _check_non_placeholder("head_commit", self.head_commit)
        if not _COMMIT_RE.match(head):
            raise ValueError(f"head_commit must be a 7-40 char lowercase hex git SHA, got {self.head_commit!r}")
        _check_non_placeholder("code_commit", self.code_commit)
        _check_non_placeholder("image", self.image)
        img_id = _check_non_placeholder("image_id", self.image_id)
        if not _IMAGE_ID_RE.match(img_id):
            raise ValueError(f"image_id must match sha256:<64 hex chars>, got {self.image_id!r}")
        _check_hex64("plan_sha256", self.plan_sha256)
        _check_hex64("expected_generator_sha256", self.expected_generator_sha256)
        _check_hex64("expected_runner_sha256", self.expected_runner_sha256)
        _check_hex64("expected_test_sha256", self.expected_test_sha256)


@dataclass(frozen=True)
class PairedOutputs:
    csv: Path = DEFAULT_PAIRED_CSV
    manifest: Path = DEFAULT_PAIRED_MANIFEST
    predictions: Path = DEFAULT_PAIRED_PREDICTIONS

    def __post_init__(self) -> None:
        resolved = (self.csv.resolve(), self.manifest.resolve(), self.predictions.resolve())
        for path in resolved:
            if path in _PROTECTED_HISTORICAL:
                raise ValueError(f"refusing to overwrite protected historical artifact: {path}")
        if len(set(resolved)) != len(resolved):
            raise ValueError("paired output paths (csv, manifest, predictions) must be distinct")
        if self.predictions.suffix != ".npz":
            raise ValueError(f"predictions path must end with .npz, got {self.predictions}")


@dataclass(frozen=True)
class PairedRunSpec:
    provenance: PairedProvenance
    kinds: tuple[str, ...] = PAIRED_KINDS
    seeds: tuple[int, ...] = syn.SEEDS
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG

    def __post_init__(self) -> None:
        if not self.kinds:
            raise ValueError("kinds must be non-empty")
        if len(set(self.kinds)) != len(self.kinds):
            raise ValueError(f"duplicate kinds are forbidden: {self.kinds!r}")
        for kind in self.kinds:
            if kind not in syn.COEF:
                raise ValueError(f"unknown fold kind {kind!r}")
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        if any(type(s) is not int for s in self.seeds):
            raise ValueError(f"seeds must be exact integers: {self.seeds!r}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"duplicate seeds are forbidden: {self.seeds!r}")


@dataclass(frozen=True)
class VerificationContract:
    expected_pairs: tuple[tuple[str, int], ...]
    expected_n_test: int = syn.N_TEST
    expected_y_test_sha256: Mapping[tuple[str, int], str] = MappingProxyType({})


def _verify_live_provenance(
    prov: PairedProvenance,
    *,
    generator_path: Path,
    runner_path: Path,
    test_path: Path,
) -> tuple[dict[str, str], dict[str, object]]:
    """Verify actual plan, generator, runner, and test file bytes (plus git when available) before any fit."""
    if not prov.plan_file.is_file():
        raise FileNotFoundError(f"plan file missing or unreadable in runner: {prov.plan_file}")
    if not test_path.is_file():
        raise FileNotFoundError(f"required test file missing for provenance hash: {test_path}")

    checks = (
        ("plan_sha256", prov.plan_file, prov.plan_sha256),
        ("generator_script_sha256", generator_path, prov.expected_generator_sha256),
        ("runner_script_sha256", runner_path, prov.expected_runner_sha256),
        ("test_sha256", test_path, prov.expected_test_sha256),
    )
    actual: dict[str, str] = {}
    for label, path, expected in checks:
        digest = _file_sha256(path)
        if digest != expected:
            raise ValueError(f"provenance mismatch for {label} ({path}): actual={digest} != expected={expected}")
        actual[label] = digest

    git_verified = False
    if shutil.which("git") is not None:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=syn.PROJECT, capture_output=True, text=True, check=False,
        )
        base_proc = subprocess.run(
            ["git", "rev-parse", "origin/main"], cwd=syn.PROJECT, capture_output=True, text=True, check=False,
        )
        if head_proc.returncode == 0 and base_proc.returncode == 0:
            live_head = head_proc.stdout.strip()
            live_base = base_proc.stdout.strip()
            if not live_head.startswith(prov.head_commit):
                raise ValueError(f"git HEAD mismatch: live={live_head} != expected={prov.head_commit}")
            if not live_base.startswith(prov.base_commit):
                raise ValueError(f"git origin/main mismatch: live={live_base} != expected={prov.base_commit}")
            git_verified = True

    verification: dict[str, object] = {
        "plan_bytes_verified_in_runner": True,
        "code_and_test_hashes_verified_in_runner": True,
        "git_verified_in_runner": git_verified,
        "git_and_image_note": (
            "verified live via git" if git_verified
            else "derived by d066_paired_launch.py host preflight; container has no git binary and runs pinned by image_id"
        ),
    }
    return actual, verification


def recoverable_share(mse_ols_start: float, mse_pred: float, mse_oracle: float) -> float | None:
    """Finite-sample share of the OLS-start -> oracle MSE gap closed by a predictor, or None if gap <= 0."""
    gap = mse_ols_start - mse_oracle
    if not (math.isfinite(gap) and math.isfinite(mse_pred)) or gap <= 0.0:
        return None
    return (mse_ols_start - mse_pred) / gap


@dataclass(frozen=True)
class PairedResult:
    kind: str
    seed: int
    mse_ols_start: float
    mse_head_only: float
    mse_full: float
    mse_oracle: float
    ratio_full_vs_head_only: float
    ratio_full_vs_ols_start: float
    ratio_head_only_vs_ols_start: float
    ratio_oracle_vs_ols_start: float
    delta_full_minus_head_only: float
    delta_full_minus_ols_start: float
    recoverable_full: float | None
    recoverable_head_only: float | None
    recoverable_status: str
    g_abs_head_only: float
    g_cpi_abs_head_only: float
    g_abs_full: float
    g_cpi_abs_full: float
    init_state_sha256: str
    trained_state_sha256_head_only: str
    trained_state_sha256_full: str
    fold_fingerprint: dict[str, str]
    head_weight_start: tuple[float, ...]
    head_weight_head_only: tuple[float, ...]
    head_weight_full: tuple[float, ...]
    y_test: np.ndarray
    pred_ols_start: np.ndarray
    pred_head_only: np.ndarray
    pred_full: np.ndarray
    pred_oracle: np.ndarray


def fit_paired(fold: syn.Fold, seed: int, cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG) -> PairedResult:
    """Fit OLS-start, trained head-only (decoder_zero=True), full, and oracle on one shared Fold."""
    fp = syn.fold_fingerprint(fold)
    head_only = syn._fit_arm(fold, seed, cfg, decoder_zero=True)
    full = syn._fit_arm(fold, seed, cfg, decoder_zero=False)
    if head_only.fold_combined_sha256 != fp["combined"] or full.fold_combined_sha256 != fp["combined"]:
        raise RuntimeError("paired arms did not operate on the exact shared Fold arrays")
    if head_only.init_state_sha256 != full.init_state_sha256:
        raise RuntimeError("paired arms did not share identical initial model/head weights")
    if (
        head_only.result.mse_nested != full.result.mse_nested
        or head_only.result.mse_oracle != full.result.mse_oracle
        or not np.array_equal(head_only.pred_ols_start, full.pred_ols_start)
        or not np.array_equal(head_only.pred_oracle, full.pred_oracle)
    ):
        raise RuntimeError("paired arms disagreed on OLS-start or oracle predictions on the shared fold")
    if head_only.g_test_max_abs != 0.0 or head_only.g_cpi_test_abs != 0.0:
        raise RuntimeError(f"decoder_zero=True produced non-zero g: max={head_only.g_test_max_abs}")

    ols = full.result.mse_nested
    head_mse = head_only.result.mse_model
    full_mse = full.result.mse_model
    oracle = full.result.mse_oracle
    if not all(math.isfinite(v) and v >= 0.0 for v in (ols, head_mse, full_mse, oracle)):
        raise RuntimeError("non-finite or negative held-out MSE in paired fit")
    if ols <= 0.0 or head_mse <= 0.0:
        raise RuntimeError("non-positive baseline MSE denominator in paired fit")

    if fold.kind == "noise":
        rec_full, rec_head, status = None, None, "not_applicable_noise"
    else:
        rec_full = recoverable_share(ols, full_mse, oracle)
        rec_head = recoverable_share(ols, head_mse, oracle)
        status = "defined" if rec_full is not None and rec_head is not None else "undefined_nonpositive_gap"

    return PairedResult(
        kind=fold.kind,
        seed=seed,
        mse_ols_start=ols,
        mse_head_only=head_mse,
        mse_full=full_mse,
        mse_oracle=oracle,
        ratio_full_vs_head_only=full_mse / head_mse,
        ratio_full_vs_ols_start=full_mse / ols,
        ratio_head_only_vs_ols_start=head_mse / ols,
        ratio_oracle_vs_ols_start=oracle / ols,
        delta_full_minus_head_only=full_mse - head_mse,
        delta_full_minus_ols_start=full_mse - ols,
        recoverable_full=rec_full,
        recoverable_head_only=rec_head,
        recoverable_status=status,
        g_abs_head_only=head_only.result.g_test_abs,
        g_cpi_abs_head_only=head_only.g_cpi_test_abs,
        g_abs_full=full.result.g_test_abs,
        g_cpi_abs_full=full.g_cpi_test_abs,
        init_state_sha256=full.init_state_sha256,
        trained_state_sha256_head_only=head_only.trained_state_sha256,
        trained_state_sha256_full=full.trained_state_sha256,
        fold_fingerprint=fp,
        head_weight_start=full.head_weight_start,
        head_weight_head_only=head_only.result.head_weight,
        head_weight_full=full.result.head_weight,
        y_test=fold.y_test.copy(),
        pred_ols_start=full.pred_ols_start,
        pred_head_only=head_only.pred_arm,
        pred_full=full.pred_arm,
        pred_oracle=full.pred_oracle,
    )


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}


def summarize_paired(results: Sequence[PairedResult]) -> dict[str, dict[str, object]]:
    """Per-fold unrounded mean/min/max summaries; rejects duplicate (kind, seed) pairs."""
    seen: set[tuple[str, int]] = set()
    by_kind: dict[str, list[PairedResult]] = {}
    for res in results:
        key = (res.kind, res.seed)
        if key in seen:
            raise ValueError(f"duplicate (kind, seed) in paired results: {key!r}")
        seen.add(key)
        by_kind.setdefault(res.kind, []).append(res)

    summary: dict[str, dict[str, object]] = {}
    metric_fields = (
        "mse_ols_start", "mse_head_only", "mse_full", "mse_oracle",
        "ratio_full_vs_head_only", "ratio_full_vs_ols_start",
        "ratio_head_only_vs_ols_start", "ratio_oracle_vs_ols_start",
        "delta_full_minus_head_only", "delta_full_minus_ols_start",
    )
    for kind, group in by_kind.items():
        valid = [r for r in group if r.recoverable_full is not None and r.recoverable_head_only is not None]
        entry: dict[str, object] = {"n_seeds": len(group), "n_valid_recoverable_seeds": len(valid)}
        for field in metric_fields:
            entry[field] = _stats([float(getattr(r, field)) for r in group])
        if kind != "noise" and len(valid) == len(group) and len(valid) >= _MIN_RECOVERABLE_SEEDS:
            entry["recoverable_full"] = _stats([r.recoverable_full for r in valid if r.recoverable_full is not None])
            entry["recoverable_head_only"] = _stats(
                [r.recoverable_head_only for r in valid if r.recoverable_head_only is not None],
            )
        else:
            entry["recoverable_full"] = None
            entry["recoverable_head_only"] = None
        summary[kind] = entry
    return summary


def _paired_csv_row(res: PairedResult, seconds: float) -> dict[str, object]:
    return {
        "fold": res.kind,
        "seed": res.seed,
        "mse_ols_start": res.mse_ols_start,
        "mse_head_only": res.mse_head_only,
        "mse_full": res.mse_full,
        "mse_oracle": res.mse_oracle,
        "ratio_full_vs_head_only": res.ratio_full_vs_head_only,
        "ratio_full_vs_ols_start": res.ratio_full_vs_ols_start,
        "ratio_head_only_vs_ols_start": res.ratio_head_only_vs_ols_start,
        "ratio_oracle_vs_ols_start": res.ratio_oracle_vs_ols_start,
        "delta_full_minus_head_only": res.delta_full_minus_head_only,
        "delta_full_minus_ols_start": res.delta_full_minus_ols_start,
        "recoverable_full": "" if res.recoverable_full is None else res.recoverable_full,
        "recoverable_head_only": "" if res.recoverable_head_only is None else res.recoverable_head_only,
        "recoverable_status": res.recoverable_status,
        "g_abs_head_only": res.g_abs_head_only,
        "g_cpi_abs_head_only": res.g_cpi_abs_head_only,
        "g_abs_full": res.g_abs_full,
        "g_cpi_abs_full": res.g_cpi_abs_full,
        "init_state_sha256": res.init_state_sha256,
        "fold_combined_sha256": res.fold_fingerprint["combined"],
        "seconds": round(seconds, 2),
    }


def _reserve_fresh_outputs(outputs: PairedOutputs) -> None:
    """Atomically reserve all three output paths via O_CREAT|O_EXCL; roll back only files created here."""
    created: list[Path] = []
    try:
        for target in (outputs.manifest, outputs.csv, outputs.predictions):
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            created.append(target)
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        raise


def _atomic_write(target: Path, write_fn: Callable[[object], None], *, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode, dir=target.parent, prefix=f".{target.name}.", suffix=".tmp",
            delete=False, newline="" if "b" not in mode else None,
        ) as fh:
            tmp_path = Path(fh.name)
            write_fn(fh)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy(src: Path, dest: Path) -> None:
    _atomic_write(dest, lambda fh: fh.write(src.read_bytes()), mode="wb")  # type: ignore[attr-defined]


def _write_paired_csv(out_csv: Path, rows: list[dict[str, object]]) -> None:
    def _dump(fh: object) -> None:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))  # type: ignore[arg-type]
        writer.writeheader()
        writer.writerows(rows)

    _atomic_write(out_csv, _dump, mode="w")


def _write_predictions(out_predictions: Path, arrays: dict[str, np.ndarray]) -> None:
    _atomic_write(out_predictions, lambda fh: np.savez(fh, **arrays), mode="wb")  # type: ignore[arg-type]


def _write_manifest(out_manifest: Path, payload: dict[str, object]) -> None:
    _atomic_write(out_manifest, lambda fh: fh.write(json.dumps(payload, indent=2) + "\n"), mode="w")  # type: ignore[attr-defined]


def _generation_paths(outputs: PairedOutputs, generation: int) -> tuple[Path, Path]:
    gen_csv = outputs.csv.parent / f".{outputs.csv.name}.gen{generation:03d}.csv"
    gen_npz = outputs.predictions.parent / f".{outputs.predictions.name}.gen{generation:03d}.npz"
    return gen_csv, gen_npz


def _assert_close(label: str, actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError(f"output verification mismatch for {label}: csv={actual!r} vs recomputed={expected!r}")


def _verify_recoverable_columns(
    row: dict[str, str],
    prefix: str,
    mses: tuple[float, float, float, float],
) -> None:
    mse_ols, mse_head, mse_full, mse_oracle = mses
    if row["fold"] == "noise":
        if row["recoverable_full"] != "" or row["recoverable_head_only"] != "" or row["recoverable_status"] != "not_applicable_noise":
            raise RuntimeError(f"noise row {prefix} must leave recoverable share blank")
        return
    rec_full = recoverable_share(mse_ols, mse_full, mse_oracle)
    rec_head = recoverable_share(mse_ols, mse_head, mse_oracle)
    if rec_full is None or rec_head is None:
        if row["recoverable_full"] != "" or row["recoverable_head_only"] != "" or row["recoverable_status"] != "undefined_nonpositive_gap":
            raise RuntimeError(f"non-positive gap row {prefix} must mark recoverable share undefined")
        return
    if row["recoverable_status"] != "defined":
        raise RuntimeError(f"expected defined recoverable_status for {prefix}, got {row['recoverable_status']!r}")
    _assert_close(f"{prefix}.recoverable_full", float(row["recoverable_full"]), rec_full)
    _assert_close(f"{prefix}.recoverable_head_only", float(row["recoverable_head_only"]), rec_head)


def _verify_row_metrics(
    row: dict[str, str],
    npz: np.lib.npyio.NpzFile,
    contract: VerificationContract | None,
) -> set[str]:
    fold, seed = row["fold"], int(row["seed"])
    prefix = f"{fold}_seed{seed}"
    keys = {f"{prefix}_{name}" for name in _PRED_KEYS}
    missing = keys - set(npz.files)
    if missing:
        raise RuntimeError(f"predictions archive missing keys for {prefix}: {sorted(missing)}")

    y = np.asarray(npz[f"{prefix}_y_test"], dtype=np.float64)
    p_ols = np.asarray(npz[f"{prefix}_pred_ols_start"], dtype=np.float64)
    p_head = np.asarray(npz[f"{prefix}_pred_head_only"], dtype=np.float64)
    p_full = np.asarray(npz[f"{prefix}_pred_full"], dtype=np.float64)
    p_oracle = np.asarray(npz[f"{prefix}_pred_oracle"], dtype=np.float64)
    if y.ndim != 1 or any(arr.shape != y.shape for arr in (p_ols, p_head, p_full, p_oracle)):
        raise RuntimeError(f"saved forecast shape mismatch for {prefix}")

    if contract is not None:
        if y.shape != (contract.expected_n_test,):
            raise RuntimeError(f"held-out row count mismatch for {prefix}: {y.shape} != ({contract.expected_n_test},)")
        expected_y_hash = contract.expected_y_test_sha256.get((fold, seed))
        if expected_y_hash is None:
            raise RuntimeError(f"missing pre-fit y_test hash for {prefix}")
        actual_y_hash = hashlib.sha256(np.ascontiguousarray(y, dtype=np.float64).tobytes()).hexdigest()
        if actual_y_hash != expected_y_hash:
            raise RuntimeError(f"ordered y_test hash mismatch for {prefix}: actual={actual_y_hash} != prefit={expected_y_hash}")

    mse_ols = float(np.mean((p_ols - y) ** 2))
    mse_head = float(np.mean((p_head - y) ** 2))
    mse_full = float(np.mean((p_full - y) ** 2))
    mse_oracle = float(np.mean((p_oracle - y) ** 2))
    expected_num = {
        "mse_ols_start": mse_ols,
        "mse_head_only": mse_head,
        "mse_full": mse_full,
        "mse_oracle": mse_oracle,
        "ratio_full_vs_head_only": mse_full / mse_head,
        "ratio_full_vs_ols_start": mse_full / mse_ols,
        "ratio_head_only_vs_ols_start": mse_head / mse_ols,
        "ratio_oracle_vs_ols_start": mse_oracle / mse_ols,
        "delta_full_minus_head_only": mse_full - mse_head,
        "delta_full_minus_ols_start": mse_full - mse_ols,
    }
    for col, expected in expected_num.items():
        _assert_close(f"{prefix}.{col}", float(row[col]), expected)
    _verify_recoverable_columns(row, prefix, (mse_ols, mse_head, mse_full, mse_oracle))
    return keys


def verify_paired_outputs(
    out_csv: Path,
    out_predictions: Path,
    contract: VerificationContract | None = None,
) -> None:
    """Reload CSV and NPZ and verify all MSEs, exact requested pairs, held-out row count, and pre-fit y_test hashes."""
    with out_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError("paired.csv contains no rows")

    seen_pairs: set[tuple[str, int]] = set()
    expected_keys: set[str] = set()
    with np.load(out_predictions, allow_pickle=False) as npz:
        for row in rows:
            pair = (row["fold"], int(row["seed"]))
            if pair in seen_pairs:
                raise RuntimeError(f"duplicate (fold, seed) row in paired.csv: {pair!r}")
            seen_pairs.add(pair)
            expected_keys.update(_verify_row_metrics(row, npz, contract))
        if set(npz.files) != expected_keys:
            extra = sorted(set(npz.files) - expected_keys)
            raise RuntimeError(f"unexpected keys in predictions archive: {extra}")

    if contract is not None:
        required_pairs = set(contract.expected_pairs)
        if seen_pairs != required_pairs:
            missing_pairs = sorted(required_pairs - seen_pairs)
            extra_pairs = sorted(seen_pairs - required_pairs)
            raise RuntimeError(f"(fold, seed) set mismatch: missing={missing_pairs}, extra={extra_pairs}")


def _record_predictions(arrays: dict[str, np.ndarray], res: PairedResult) -> None:
    prefix = f"{res.kind}_seed{res.seed}"
    for name in _PRED_KEYS:
        arrays[f"{prefix}_{name}"] = np.asarray(getattr(res, name), dtype=np.float64)


def _initial_manifest(
    spec: PairedRunSpec,
    hashes: dict[str, str],
    verification: dict[str, object],
    fingerprints: dict[str, dict[str, str]],
) -> dict[str, object]:
    cfg, prov = spec.cfg, spec.provenance
    return {
        "experiment": "Amendment A Wave A-prime: paired synthetic baseline and oracle",
        "status": "running",
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_utc": None,
        "interrupted_utc": None,
        "error": None,
        "elapsed_seconds_total": None,
        "completed_runs": 0,
        "expected_runs": len(spec.kinds) * len(spec.seeds),
        "checkpoint_generation": 0,
        "checkpoint_files": {},
        "current_run": None,
        "branch": "diag/d066-leakdown",
        "base_commit": prov.base_commit,
        "head_commit": prov.head_commit,
        "code_commit": prov.code_commit,
        "plan_file": str(prov.plan_file),
        "plan_sha256": hashes["plan_sha256"],
        "baseline_generator_sha256": BASELINE_GENERATOR_SHA256,
        "generator_script_sha256": hashes["generator_script_sha256"],
        "runner_script_sha256": hashes["runner_script_sha256"],
        "test_sha256": hashes["test_sha256"],
        "model_source_sha256": _model_source_hashes(),
        "provenance_verification": verification,
        "image": prov.image,
        "image_id": prov.image_id,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "config": {
            "B": syn.B, "T": syn.T, "N": syn.N, "H": syn.H, "N_TEST": syn.N_TEST,
            "FEATURES": syn.FEATURES, "HORIZON": syn.HORIZON,
            "epochs": cfg.epochs, "lr": cfg.lr, "weight_decay": cfg.weight_decay,
            "linear_head_lr_ratio": syn.training.LINEAR_HEAD_LR_RATIO,
            "linear_head_weight_decay": syn.training.LINEAR_HEAD_WEIGHT_DECAY,
            "dropout": cfg.dropout, "hidden": cfg.hidden,
        },
        "folds": list(spec.kinds),
        "seeds": list(spec.seeds),
        "fold_fingerprints": fingerprints,
        "output_sha256": {},
        "summary": {},
        "real_data_read": False,
        "historical_d066_match_claimed": False,
        "pilot_disclosure": (
            "Five-seed noise_e20 full/OLS-start mean ratio 1.0334 was observed before Amendment A "
            "in reproduction.csv; treated as a disclosed pilot, not a threshold. "
            "An earlier interrupted buffered run wrote no outcome."
        ),
    }


def _commit_generation(
    outputs: PairedOutputs,
    manifest: dict[str, object],
    rows: list[dict[str, object]],
    pred_arrays: dict[str, np.ndarray],
    prev_gen_files: tuple[Path, Path] | None,
) -> tuple[Path, Path]:
    """Write staged CSV+NPZ for generation g, publish atomically via manifest replace, then prune g-1."""
    generation = len(rows)
    gen_csv, gen_npz = _generation_paths(outputs, generation)
    try:
        _write_paired_csv(gen_csv, rows)
        _write_predictions(gen_npz, pred_arrays)
        gen_hashes = {"paired_csv": _file_sha256(gen_csv), "paired_predictions_npz": _file_sha256(gen_npz)}
        candidate = {
            **manifest,
            "completed_runs": generation,
            "checkpoint_generation": generation,
            "checkpoint_files": {"paired_csv": gen_csv.name, "paired_predictions_npz": gen_npz.name},
            "output_sha256": gen_hashes,
        }
        _write_manifest(outputs.manifest, candidate)
        manifest.update(candidate)
    except BaseException:
        gen_csv.unlink(missing_ok=True)
        gen_npz.unlink(missing_ok=True)
        raise
    if prev_gen_files is not None:
        prev_gen_files[0].unlink(missing_ok=True)
        prev_gen_files[1].unlink(missing_ok=True)
    return gen_csv, gen_npz


def _promote_generation(outputs: PairedOutputs, committed_gen: tuple[Path, Path] | None) -> tuple[Path, Path]:
    if committed_gen is None:
        raise RuntimeError("no paired generation committed")
    _atomic_copy(committed_gen[0], outputs.csv)
    _atomic_copy(committed_gen[1], outputs.predictions)
    return committed_gen


def run_paired(
    outputs: PairedOutputs,
    log: Callable[[str], None],
    spec: PairedRunSpec,
    *,
    test_path: Path | None = None,
) -> list[PairedResult]:
    """Run paired Wave A-prime grid with consistent-generation checkpoints and full final audit."""
    hashes, verification = _verify_live_provenance(
        spec.provenance,
        generator_path=Path(syn.__file__).resolve(),
        runner_path=Path(__file__).resolve(),
        test_path=DEFAULT_TEST_PATH if test_path is None else test_path,
    )
    _reserve_fresh_outputs(outputs)

    fingerprints: dict[str, dict[str, str]] = {}
    prefit_y_hashes: dict[tuple[str, int], str] = {}
    manifest = _initial_manifest(spec, hashes, verification, fingerprints)
    _write_manifest(outputs.manifest, manifest)

    t0 = time.monotonic()
    results: list[PairedResult] = []
    rows: list[dict[str, object]] = []
    pred_arrays: dict[str, np.ndarray] = {}
    committed_gen: tuple[Path, Path] | None = None
    try:
        for kind in spec.kinds:
            for seed in spec.seeds:
                fold = syn.make_fold(seed, kind)
                run_key = f"{kind}_seed{seed}"
                fp = syn.fold_fingerprint(fold)
                fingerprints[run_key] = fp
                prefit_y_hashes[(kind, seed)] = fp["y_test"]
                manifest["current_run"] = run_key
                _write_manifest(outputs.manifest, manifest)

                t_seed = time.monotonic()
                res = fit_paired(fold, seed, spec.cfg)
                dt = time.monotonic() - t_seed
                results.append(res)
                _record_predictions(pred_arrays, res)
                rows.append(_paired_csv_row(res, dt))
                committed_gen = _commit_generation(outputs, manifest, rows, pred_arrays, committed_gen)
                rec_str = "n/a" if res.recoverable_full is None else f"{res.recoverable_full:.4f}"
                log(
                    f"paired {kind} seed {seed} full/head={res.ratio_full_vs_head_only:.4f} "
                    f"full/ols={res.ratio_full_vs_ols_start:.4f} rec_full={rec_str} elapsed={dt:.1f}s"
                )

        promoted = _promote_generation(outputs, committed_gen)
        contract = VerificationContract(
            expected_pairs=tuple((k, s) for k in spec.kinds for s in spec.seeds),
            expected_n_test=syn.N_TEST,
            expected_y_test_sha256=prefit_y_hashes,
        )
        verify_paired_outputs(outputs.csv, outputs.predictions, contract)
        final_manifest = {
            **manifest,
            "current_run": None,
            "checkpoint_files": {"paired_csv": outputs.csv.name, "paired_predictions_npz": outputs.predictions.name},
            "output_sha256": {
                "paired_csv": _file_sha256(outputs.csv),
                "paired_predictions_npz": _file_sha256(outputs.predictions),
            },
            "status": "complete",
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds_total": round(time.monotonic() - t0, 2),
            "summary": summarize_paired(results),
        }
        _write_manifest(outputs.manifest, final_manifest)
        manifest.update(final_manifest)
        promoted[0].unlink(missing_ok=True)
        promoted[1].unlink(missing_ok=True)
    except BaseException as exc:
        manifest["status"] = "interrupted"
        manifest["interrupted_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest["elapsed_seconds_total"] = round(time.monotonic() - t0, 2)
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _write_manifest(outputs.manifest, manifest)
        raise
    return results


def _log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Amendment A Wave A-prime paired synthetic runner",
        allow_abbrev=False,
    )
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_PAIRED_CSV)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_PAIRED_MANIFEST)
    parser.add_argument("--out-predictions", type=Path, default=DEFAULT_PAIRED_PREDICTIONS)
    parser.add_argument("--kinds", nargs="+", default=list(PAIRED_KINDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(syn.SEEDS))
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--head-commit", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--image", default="abacus-v5-contract-check")
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--expected-generator-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-test-sha256", required=True)
    args = parser.parse_args(argv)
    outputs = PairedOutputs(csv=args.out_csv, manifest=args.out_manifest, predictions=args.out_predictions)
    spec = PairedRunSpec(
        provenance=PairedProvenance(
            base_commit=args.base_commit,
            head_commit=args.head_commit,
            code_commit=args.code_commit,
            image=args.image,
            image_id=args.image_id,
            plan_file=args.plan_file,
            plan_sha256=args.plan_sha256,
            expected_generator_sha256=args.expected_generator_sha256,
            expected_runner_sha256=args.expected_runner_sha256,
            expected_test_sha256=args.expected_test_sha256,
        ),
        kinds=tuple(args.kinds),
        seeds=tuple(args.seeds),
    )
    syn.configure_cpu()
    run_paired(outputs, _log, spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
