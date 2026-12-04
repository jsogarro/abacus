"""Amendment A Wave D: learnability curve generator mode, runner, atomic checkpoints, and audit.

Implements the predeclared 120-cell Wave D learnability design:
conditions in {noise, strong}, nested training prefixes B in {109, 218, 436} from a 436-row master
training set paired with one common 500-row held-out test set, disconnected nuisance counts in
{29, 5} (total N in {31, 7}), nuisance regimes in {iid, persistent_correlated} (AR(1) rho=0.9 with
pairwise innovation correlation 0.3 across nuisance nodes), and seeds 0-4.

Reuses production model fitting and train-only Phase B stage probes from ``d066_leakdown`` without
copying any production model code, pins exact new-generator and frozen Wave A-prime/B+C evidence
hashes in provenance, and audits all 120 cells and ordered held-out forecasts before completion.
Reads no real dataset or empirical verification file.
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
import time
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_leakdown as bc  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402

from abacus_core.model import training  # noqa: E402

D_CONDITIONS: tuple[str, ...] = ("noise", "strong")
D_TRAIN_SIZES: tuple[int, ...] = (109, 218, 436)
D_MASTER_TRAIN = 436
D_N_TEST: int = syn.N_TEST
D_NUISANCE_COUNTS: tuple[int, ...] = (29, 5)
D_NUISANCE_REGIMES: tuple[str, ...] = ("iid", "persistent_correlated")
D_SEEDS: tuple[int, ...] = syn.SEEDS
D_NUISANCE_RHO = 0.9
D_NUISANCE_PAIRWISE_CORR = 0.3
D_MAX_DECLARED_NUISANCE = max(D_NUISANCE_COUNTS)
_MIN_VALID_SEEDS = 5

PINNED_PAIRED_MANIFEST_SHA256 = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
PINNED_BC_MANIFEST_SHA256 = "cde7f8ecf79b54e190ab83271444ef739a75973d7a85719f7ff560dfbecc0a0a"

_CORE_TRAIN_NS = 2026112801
_CORE_TEST_NS = 2026112802
_NUIS_TRAIN_NS = 2026112803
_NUIS_TEST_NS = 2026112804

D_GENERATOR_ASSUMPTIONS: tuple[str, ...] = (
    "Wave D preserves N_noise in {29, 5} literally as disconnected nuisance nodes beyond CPI (node 0) "
    "and planted neighbour (node 1), yielding total node counts N in {31, 7}.",
    "Because Wave A-prime and B+C used N=30 (28 disconnected nodes) and a 109+500 single-draw layout, "
    "no Wave D cell is a byte-identical rerun of Wave A-prime/B+C; A-prime/B+C appear only as separately "
    "labeled non-comparable references.",
    "Within each (condition, n_nuisance, nuisance_regime, seed), one 436-row master training set and one "
    "500-row held-out test set are drawn from independent train/test RNG streams; B in {109, 218, 436} "
    "takes exact training prefixes [:B] paired with the identical common 500-row held-out test set.",
    "Core CPI (AR(1) rho=0.8 + Fourier-2 calendar), planted neighbour (iid for noise, AR(1) rho=0.9 for "
    "strong), head features, labels y, and oracle regressor come from a core RNG stream independent of "
    "n_nuisance and nuisance_regime, keeping core draws, labels, OLS-start, and oracle exact across "
    "nuisance counts and regimes at matched (condition, B, seed).",
    "Nuisance regime 'iid' draws independent N(0, 1) values across (sample, step, nuisance_node, feature). "
    "Nuisance regime 'persistent_correlated' generates stationary unit-variance AR(1) (rho=0.9) series per "
    "feature channel with cross-nuisance equicorrelated innovations (pairwise correlation 0.3 via Cholesky "
    "factorization); CPI and planted neighbour remain independent of nuisance nodes.",
    "The graph keeps the single directed edge NBR -> CPI (relation 0); all n_nuisance nodes remain "
    "disconnected. Each cell fits production C2 full ST-GNN and train-only Phase B probes (trained and "
    "untrained) via d066_leakdown helpers on the exact shared Fold.",
)

_VER_DIR = syn.PROJECT / "verification" / "d066-leakdown"
DEFAULT_LEARNABILITY_CSV = _VER_DIR / "learnability.csv"
DEFAULT_D_STAGES_CSV = _VER_DIR / "learnability-stages.csv"
DEFAULT_D_MANIFEST = _VER_DIR / "d-manifest.json"
DEFAULT_D_PREDICTIONS = _VER_DIR / "d-predictions.npz"
DEFAULT_D_TEST_PATH = syn.PROJECT / "tests" / "tooling" / "test_d066_learnability.py"
DEFAULT_D_LAUNCHER_PATH = _THIS_DIR / "d066_d_launch.py"

_CANONICAL_ROLE_PATHS = (
    DEFAULT_LEARNABILITY_CSV.resolve(),
    DEFAULT_D_STAGES_CSV.resolve(),
    DEFAULT_D_MANIFEST.resolve(),
    DEFAULT_D_PREDICTIONS.resolve(),
)
_CANONICAL_OUTPUTS = frozenset(_CANONICAL_ROLE_PATHS)

_PROTECTED_OUTPUTS = frozenset({
    (_VER_DIR / "reproduction.csv").resolve(),
    (_VER_DIR / "manifest.json").resolve(),
    (_VER_DIR / "paired.csv").resolve(),
    (_VER_DIR / "paired-manifest.json").resolve(),
    (_VER_DIR / "paired-predictions.npz").resolve(),
    (_VER_DIR / "stages.csv").resolve(),
    (_VER_DIR / "decomposition.csv").resolve(),
    (_VER_DIR / "dynamics.csv").resolve(),
    (_VER_DIR / "bc-manifest.json").resolve(),
    (_VER_DIR / "bc-predictions.npz").resolve(),
    (_VER_DIR / "README.md").resolve(),
    (_VER_DIR / "analysis.md").resolve(),
})

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_PLACEHOLDERS = frozenset({"", "tbd", "todo", "unknown", "none", "n/a", "na", "placeholder", "dummy"})
_CELL_PRED_KEYS = ("pred_ols_start", "pred_full", "pred_oracle")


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


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _digest_named_arrays(arrays: Sequence[tuple[str, np.ndarray]]) -> dict[str, str]:
    combined = hashlib.sha256()
    digests: dict[str, str] = {}
    for name, arr in arrays:
        raw = np.ascontiguousarray(arr).tobytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        combined.update(raw)
    digests["combined"] = combined.hexdigest()
    return digests


def core_fingerprint(fold: syn.Fold) -> dict[str, str]:
    """SHA-256 digests of CPI/NBR node tensors, head columns, labels, and oracle regressors."""
    return _digest_named_arrays((
        ("x_train_core", fold.x_train[:, :, :2, :].detach().cpu().numpy()),
        ("x_test_core", fold.x_test[:, :, :2, :].detach().cpu().numpy()),
        ("f_train", fold.f_train),
        ("f_test", fold.f_test),
        ("y_train", fold.y_train),
        ("y_test", fold.y_test),
        ("nbr_train", fold.nbr_train),
        ("nbr_test", fold.nbr_test),
    ))


def test_set_fingerprint(fold: syn.Fold) -> dict[str, str]:
    """SHA-256 digests of the ordered held-out test set arrays."""
    return _digest_named_arrays((
        ("x_test", fold.x_test.detach().cpu().numpy()),
        ("f_test", fold.f_test),
        ("y_test", fold.y_test),
        ("nbr_test", fold.nbr_test),
    ))


@dataclass(frozen=True)
class DCellId:
    condition: str
    n_train: int
    n_nuisance: int
    nuisance_regime: str
    seed: int

    @property
    def n_nodes(self) -> int:
        return 2 + self.n_nuisance

    @property
    def cell_key(self) -> str:
        return f"{self.condition}_B{self.n_train}_nuis{self.n_nuisance}_{self.nuisance_regime}_seed{self.seed}"

    @property
    def master_key(self) -> str:
        return f"{self.condition}_nuis{self.n_nuisance}_{self.nuisance_regime}_seed{self.seed}"

    @property
    def group_key(self) -> str:
        return f"B{self.n_train}_nuis{self.n_nuisance}_{self.nuisance_regime}"


def build_cell_grid(
    *,
    conditions: Sequence[str] = D_CONDITIONS,
    train_sizes: Sequence[int] = D_TRAIN_SIZES,
    nuisance_counts: Sequence[int] = D_NUISANCE_COUNTS,
    nuisance_regimes: Sequence[str] = D_NUISANCE_REGIMES,
    seeds: Sequence[int] = D_SEEDS,
) -> tuple[DCellId, ...]:
    """Return ordered predeclared Wave D cells (120 for default settings)."""
    return tuple(
        DCellId(cond, n_tr, n_nuis, regime, seed)
        for cond in conditions
        for n_nuis in nuisance_counts
        for regime in nuisance_regimes
        for seed in seeds
        for n_tr in train_sizes
    )


def _equicorr_cholesky(n: int, corr: float) -> np.ndarray:
    if n < 1:
        raise ValueError(f"n_nuisance must be >= 1, got {n}")
    min_corr = -1.0 / (n - 1) if n > 1 else -1.0
    if not (min_corr < corr < 1.0):
        raise ValueError(f"invalid equicorrelation {corr} for n={n}")
    cov = np.full((n, n), corr, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    return np.linalg.cholesky(cov)


def _generate_core_split(
    rng: np.random.Generator,
    n_samples: int,
    condition: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate independent CPI/NBR core features, AR head columns, labels, and origin neighbour."""
    x_core = rng.standard_normal((n_samples, syn.T, 2, syn.FEATURES))
    s = syn._ar1(rng, n_samples, syn.T, 0.8)
    nbr = syn._ar1(rng, n_samples, syn.T, syn.NBR_RHO[condition])
    month = rng.integers(0, 12, n_samples)
    eps_y = rng.standard_normal(n_samples)

    ang = 2.0 * np.pi * month / 12.0
    sin1, cos1, sin2, cos2 = np.sin(ang), np.cos(ang), np.sin(2.0 * ang), np.cos(2.0 * ang)
    x_core[:, :, syn.CPI, 0] = s
    x_core[:, :, syn.NBR, 0] = nbr
    for ch, vec in zip(range(2, 6), (sin1, cos1, sin2, cos2), strict=True):
        x_core[:, :, syn.CPI, ch] = vec[:, None]
    x_core[:, :, syn.CPI, 1] = 1.0
    x_core[:, :, syn.NBR, 1] = 1.0

    y = (
        0.7 * s[:, -1]
        + 0.5 * sin1
        + 0.3 * cos1
        + syn.COEF[condition] * nbr[:, -1]
        + math.sqrt(syn.NOISE_VAR) * eps_y
    )
    feats = np.column_stack([
        s[:, -1], s[:, -2], s[:, -3], s[:, -7], s[:, -13], s[:, -12:].std(1),
        sin1, cos1, sin2, cos2,
    ])
    return x_core, feats, y, nbr[:, -1]


def _generate_nuisance_split(
    rng: np.random.Generator,
    n_samples: int,
    n_nuisance: int,
    regime: str,
) -> np.ndarray:
    """Generate disconnected nuisance nodes under iid or stationary AR(1) equicorrelated innovations."""
    draw_nodes = max(n_nuisance, D_MAX_DECLARED_NUISANCE)
    z = rng.standard_normal((n_samples, syn.T, draw_nodes, syn.FEATURES))[:, :, :n_nuisance, :]
    if regime == "iid":
        return z
    if regime != "persistent_correlated":
        raise ValueError(f"unknown nuisance_regime {regime!r}")

    chol = _equicorr_cholesky(n_nuisance, D_NUISANCE_PAIRWISE_CORR)
    innov = np.einsum("mn,stnc->stmc", chol, z)
    out = np.empty_like(innov)
    out[:, 0, :, :] = innov[:, 0, :, :]
    scale = math.sqrt(1.0 - D_NUISANCE_RHO * D_NUISANCE_RHO)
    for t in range(1, syn.T):
        out[:, t, :, :] = D_NUISANCE_RHO * out[:, t - 1, :, :] + scale * innov[:, t, :, :]
    return out


@dataclass(frozen=True)
class LearnabilityMaster:
    condition: str
    n_nuisance: int
    n_nodes: int
    nuisance_regime: str
    seed: int
    master_train_size: int
    n_test: int
    fold_master: syn.Fold
    master_fingerprint: dict[str, str]
    test_fingerprint: dict[str, str]
    core_fingerprint: dict[str, str]


@dataclass(frozen=True)
class SplitSizes:
    master_train_size: int = D_MASTER_TRAIN
    n_test: int = D_N_TEST


DEFAULT_SPLIT_SIZES = SplitSizes()


def make_learnability_master(
    seed: int,
    condition: str,
    *,
    n_nuisance: int,
    nuisance_regime: str,
    split: SplitSizes = DEFAULT_SPLIT_SIZES,
) -> LearnabilityMaster:
    """Generate one master training split (default 436) and common held-out split (default 500)."""
    master_train_size, n_test = split.master_train_size, split.n_test
    if condition not in D_CONDITIONS:
        raise ValueError(f"unknown Wave D condition {condition!r}; expected one of {D_CONDITIONS}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed must be a non-negative exact int, got {seed!r}")
    if type(n_nuisance) is not int or n_nuisance < 1:
        raise ValueError(f"n_nuisance must be a positive exact int, got {n_nuisance!r}")
    if nuisance_regime not in D_NUISANCE_REGIMES:
        raise ValueError(f"unknown nuisance_regime {nuisance_regime!r}; expected one of {D_NUISANCE_REGIMES}")
    if type(master_train_size) is not int or master_train_size < 2:
        raise ValueError(f"master_train_size must be an exact int >= 2, got {master_train_size!r}")
    if type(n_test) is not int or n_test < 1:
        raise ValueError(f"n_test must be a positive exact int, got {n_test!r}")

    core_tr_rng = np.random.default_rng(np.random.SeedSequence([_CORE_TRAIN_NS, seed]))
    core_te_rng = np.random.default_rng(np.random.SeedSequence([_CORE_TEST_NS, seed]))
    nuis_tr_rng = np.random.default_rng(np.random.SeedSequence([_NUIS_TRAIN_NS, seed]))
    nuis_te_rng = np.random.default_rng(np.random.SeedSequence([_NUIS_TEST_NS, seed]))

    xc_tr, f_tr, y_tr, nbr_tr = _generate_core_split(core_tr_rng, master_train_size, condition)
    xc_te, f_te, y_te, nbr_te = _generate_core_split(core_te_rng, n_test, condition)
    xn_tr = _generate_nuisance_split(nuis_tr_rng, master_train_size, n_nuisance, nuisance_regime)
    xn_te = _generate_nuisance_split(nuis_te_rng, n_test, n_nuisance, nuisance_regime)

    x_tr = torch.tensor(np.concatenate([xc_tr, xn_tr], axis=2), dtype=torch.float32)
    x_te = torch.tensor(np.concatenate([xc_te, xn_te], axis=2), dtype=torch.float32)
    fold_master = syn.Fold(x_tr, x_te, f_tr, f_te, y_tr, y_te, nbr_tr, nbr_te, condition)
    return LearnabilityMaster(
        condition=condition,
        n_nuisance=n_nuisance,
        n_nodes=2 + n_nuisance,
        nuisance_regime=nuisance_regime,
        seed=seed,
        master_train_size=master_train_size,
        n_test=n_test,
        fold_master=fold_master,
        master_fingerprint=syn.fold_fingerprint(fold_master),
        test_fingerprint=test_set_fingerprint(fold_master),
        core_fingerprint=core_fingerprint(fold_master),
    )


def slice_train_prefix(master: LearnabilityMaster, n_train: int) -> syn.Fold:
    """Slice exact nested training prefix [:n_train] paired with master's common held-out set."""
    if type(n_train) is not int or not (2 <= n_train <= master.master_train_size):
        raise ValueError(f"n_train must be an exact int in [2, {master.master_train_size}], got {n_train!r}")
    fm = master.fold_master
    return syn.Fold(
        fm.x_train[:n_train].clone(),
        fm.x_test.clone(),
        fm.f_train[:n_train].copy(),
        fm.f_test.copy(),
        fm.y_train[:n_train].copy(),
        fm.y_test.copy(),
        fm.nbr_train[:n_train].copy(),
        fm.nbr_test.copy(),
        fm.kind,
    )


def verify_master_nesting(master: LearnabilityMaster, folds_by_b: Mapping[int, syn.Fold]) -> None:
    """Assert every B-fold is an exact training prefix of master and shares master's common held-out set."""
    fm = master.fold_master
    for n_tr, fold in sorted(folds_by_b.items()):
        if not (
            torch.equal(fold.x_train, fm.x_train[:n_tr])
            and np.array_equal(fold.f_train, fm.f_train[:n_tr])
            and np.array_equal(fold.y_train, fm.y_train[:n_tr])
            and np.array_equal(fold.nbr_train, fm.nbr_train[:n_tr])
        ):
            raise ValueError(f"nested training prefix mismatch for B={n_tr} ({master.condition} seed {master.seed})")
        if test_set_fingerprint(fold) != master.test_fingerprint:
            raise ValueError(f"common held-out test set mismatch for B={n_tr} ({master.condition} seed {master.seed})")


def verify_core_invariance(masters: Sequence[LearnabilityMaster]) -> None:
    """Assert CPI/NBR/head/label/oracle core arrays match across nuisance counts/regimes per (condition, seed)."""
    ref_by_key: dict[tuple[str, int], dict[str, str]] = {}
    for m in masters:
        key = (m.condition, m.seed)
        if key not in ref_by_key:
            ref_by_key[key] = m.core_fingerprint
        elif m.core_fingerprint != ref_by_key[key]:
            raise ValueError(
                f"core invariance violation for {m.condition} seed {m.seed} "
                f"(n_nuisance={m.n_nuisance}, regime={m.nuisance_regime})",
            )


@dataclass(frozen=True)
class DCellResult:
    cell_id: DCellId
    mse_ols_start: float
    mse_full: float
    mse_oracle: float
    recoverable_full: float | None
    recoverable_status: str
    g_max_full: float
    init_model_sha256: str
    trained_model_sha256: str
    trained_state_sha256: str
    fold_fingerprint: dict[str, str]
    test_set_sha256: str
    y_test: np.ndarray
    pred_ols_start: np.ndarray
    pred_full: np.ndarray
    pred_oracle: np.ndarray
    stage_records: tuple[bc.StageProbeRecord, ...]


@dataclass(frozen=True)
class _ProbeBindContext:
    cell_id: DCellId
    fold: syn.Fold
    ols_tr: np.ndarray
    ols_te: np.ndarray


def _verify_stage_probe_binding(
    bind: _ProbeBindContext,
    model: bc.STGNN,
    active_head: bc.ArHead,
    records: Sequence[bc.StageProbeRecord],
) -> None:
    """Verify every intermediate ridge probe was fit on the exact B-prefix training fold."""
    r_train = bind.fold.y_train - bind.ols_tr
    if len(r_train) != bind.cell_id.n_train:
        raise RuntimeError(f"stage probe B-prefix length mismatch for {bind.cell_id.cell_key}")
    rep_tr = bc._extract_representations(model, active_head, bind.fold.x_train, bind.fold.f_train)
    rep_te = bc._extract_representations(model, active_head, bind.fold.x_test, bind.fold.f_test)
    rep_tr["B1_input"] = bind.fold.x_train[:, :, syn.NBR, 0].detach().cpu().numpy().astype(np.float64)
    rep_te["B1_input"] = bind.fold.x_test[:, :, syn.NBR, 0].detach().cpu().numpy().astype(np.float64)
    for rec in records:
        if rec.stage in bc.RAW_STAGES:
            continue
        expected = bc.fit_ridge_loocv(rep_tr[rec.stage], r_train, rep_te[rec.stage])
        expected_pred = bind.ols_te + expected.pred_test
        if (
            rec.selected_alpha != expected.selected_alpha
            or rec.train_loo_mse is None
            or not math.isclose(rec.train_loo_mse, expected.train_loo_mse, rel_tol=1e-12, abs_tol=1e-12)
            or not np.allclose(rec.pred_test, expected_pred, rtol=1e-12, atol=1e-12)
        ):
            raise RuntimeError(
                f"stage probe B-prefix binding mismatch for {bind.cell_id.cell_key}/{rec.model_state}/{rec.stage}",
            )


def fit_d_cell(
    cell_id: DCellId,
    fold: syn.Fold,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> DCellResult:
    """Fit production C2 full arm and registered train-only Phase B probes on one shared Wave D Fold."""
    if fold.kind != cell_id.condition:
        raise ValueError(f"fold kind {fold.kind!r} does not match cell condition {cell_id.condition!r}")
    if len(fold.y_train) != cell_id.n_train or fold.x_train.shape[2] != cell_id.n_nodes:
        raise ValueError(f"fold shape mismatch for {cell_id.cell_key}")

    fp = syn.fold_fingerprint(fold)
    test_sha = test_set_fingerprint(fold)["combined"]
    untrained_model, ols_head, ols_scale = bc._build_initial_components(fold, cell_id.seed, cfg)
    untrained_sha = syn._state_sha256(untrained_model)
    ols_tr, ols_te = bc._ols_start_predictions(fold, ols_head, ols_scale)

    c2 = bc._fit_c2_full(fold, cell_id.seed, cfg)
    if c2.fold_combined_sha256 != fp["combined"]:
        raise RuntimeError(f"C2_full did not operate on the exact shared Fold arrays for {cell_id.cell_key}")
    if c2.init_model_sha256 != untrained_sha:
        raise RuntimeError(f"C2_full did not share identical initial STGNN weights for {cell_id.cell_key}")
    if not np.array_equal(c2.pred_ols_start, ols_te):
        raise RuntimeError(f"C2_full disagreed on OLS-start predictions for {cell_id.cell_key}")
    if c2.head is None:
        raise RuntimeError(f"C2_full missing trained ArHead for {cell_id.cell_key}")

    pred_oracle = syn._oracle_predict(fold).astype(np.float64)
    mse_ols = bc._mse(ols_te, fold.y_test)
    mse_full = bc._mse(c2.pred_test, fold.y_test)
    mse_oracle = bc._mse(pred_oracle, fold.y_test)
    if not all(math.isfinite(v) and v >= 0.0 for v in (mse_ols, mse_full, mse_oracle)):
        raise RuntimeError(f"non-finite or negative held-out MSE for {cell_id.cell_key}")
    if mse_ols <= 0.0:
        raise RuntimeError(f"non-positive OLS-start MSE denominator for {cell_id.cell_key}")

    if cell_id.condition == "noise":
        rec_full, rec_status = None, "not_applicable_noise"
    else:
        rec_full = paired.recoverable_share(mse_ols, mse_full, mse_oracle)
        rec_status = "defined" if rec_full is not None else "undefined_nonpositive_gap"

    probe_ctx = bc._ProbeContext(fold, cell_id.seed, ols_tr, ols_te, mse_ols, mse_oracle)
    trained_stages = bc._probe_model_stages(probe_ctx, c2.model, c2.head, "trained")
    untrained_stages = bc._probe_model_stages(probe_ctx, untrained_model, ols_head, "untrained")
    bind_ctx = _ProbeBindContext(cell_id, fold, ols_tr, ols_te)
    _verify_stage_probe_binding(bind_ctx, c2.model, c2.head, trained_stages)
    _verify_stage_probe_binding(bind_ctx, untrained_model, ols_head, untrained_stages)
    stage_records = (*trained_stages, *untrained_stages)
    return DCellResult(
        cell_id=cell_id,
        mse_ols_start=mse_ols,
        mse_full=mse_full,
        mse_oracle=mse_oracle,
        recoverable_full=rec_full,
        recoverable_status=rec_status,
        g_max_full=c2.g_test_max_abs,
        init_model_sha256=untrained_sha,
        trained_model_sha256=c2.trained_model_sha256,
        trained_state_sha256=c2.trained_state_sha256,
        fold_fingerprint=fp,
        test_set_sha256=test_sha,
        y_test=fold.y_test.copy(),
        pred_ols_start=ols_te.copy(),
        pred_full=c2.pred_test.copy(),
        pred_oracle=pred_oracle,
        stage_records=stage_records,
    )


def _stats(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "min": float(np.min(arr)), "max": float(np.max(arr))}


def _summarize_stage_group(
    cells: Sequence[DCellResult],
    *,
    include_share: bool,
) -> dict[str, dict[str, dict[str, object]]]:
    n_seeds = len(cells)
    by_mode_stage: dict[tuple[str, str], list[bc.StageProbeRecord]] = {}
    for cell in cells:
        for st in cell.stage_records:
            by_mode_stage.setdefault((st.model_state, st.stage), []).append(st)

    out: dict[str, dict[str, dict[str, object]]] = {"trained": {}, "untrained": {}}
    for mode in ("trained", "untrained"):
        for stage in bc.ALL_STAGES:
            recs = by_mode_stage.get((mode, stage), [])
            if not recs:
                continue
            entry: dict[str, object] = {
                "mse_stage": _stats([r.mse_stage for r in recs]),
                "ratio_vs_ols_start": _stats([r.ratio_vs_ols_start for r in recs]),
            }
            if include_share:
                valid = [float(r.recoverable_share) for r in recs if r.recoverable_share is not None]
                entry["recoverable_share"] = (
                    _stats(valid) if len(valid) == n_seeds and n_seeds >= _MIN_VALID_SEEDS else None
                )
            else:
                entry["recoverable_share"] = None
            out[mode][stage] = entry
    return out


def summarize_d(results: Sequence[DCellResult]) -> dict[str, object]:
    """Summarize five-seed absolute MSEs, oracle ceilings, recoverable shares, noise controls, and stage drops."""
    grouped: dict[tuple[int, int, str], dict[str, list[DCellResult]]] = {}
    for res in results:
        cid = res.cell_id
        grouped.setdefault((cid.n_train, cid.n_nuisance, cid.nuisance_regime), {}).setdefault(cid.condition, []).append(res)

    by_group: dict[str, dict[str, object]] = {}
    for (n_train, n_nuis, regime), by_cond in sorted(grouped.items()):
        group_key = f"B{n_train}_nuis{n_nuis}_{regime}"
        strong_cells = sorted(by_cond.get("strong", []), key=lambda r: r.cell_id.seed)
        noise_cells = sorted(by_cond.get("noise", []), key=lambda r: r.cell_id.seed)

        noise_summary: dict[str, object] | None = None
        noise_ratio_mean: float | None = None
        if noise_cells:
            noise_ratios = [r.mse_full / r.mse_ols_start for r in noise_cells]
            noise_ratio_mean = float(np.mean(np.asarray(noise_ratios, dtype=np.float64)))
            noise_summary = {
                "n_seeds": len(noise_cells),
                "mse_ols_start": _stats([r.mse_ols_start for r in noise_cells]),
                "mse_full": _stats([r.mse_full for r in noise_cells]),
                "mse_oracle": _stats([r.mse_oracle for r in noise_cells]),
                "ratio_full_vs_ols_start": _stats(noise_ratios),
                "delta_full_minus_ols_start": _stats([r.mse_full - r.mse_ols_start for r in noise_cells]),
                "noise_parity_max_ratio": bc.NOISE_PARITY_MAX_RATIO,
                "noise_parity_failure": bool(noise_ratio_mean > bc.NOISE_PARITY_MAX_RATIO),
                "recoverable_full": None,
                "stages": _summarize_stage_group(noise_cells, include_share=False),
            }

        strong_summary: dict[str, object] | None = None
        stage_ranking: dict[str, object] | None = None
        if strong_cells:
            valid = [float(r.recoverable_full) for r in strong_cells if r.recoverable_full is not None]
            strong_rec = _stats(valid) if len(valid) == len(strong_cells) and len(valid) >= _MIN_VALID_SEEDS else None
            strong_summary = {
                "n_seeds": len(strong_cells),
                "n_valid_recoverable_seeds": len(valid),
                "mse_ols_start": _stats([r.mse_ols_start for r in strong_cells]),
                "mse_full": _stats([r.mse_full for r in strong_cells]),
                "mse_oracle": _stats([r.mse_oracle for r in strong_cells]),
                "ratio_full_vs_ols_start": _stats([r.mse_full / r.mse_ols_start for r in strong_cells]),
                "ratio_oracle_vs_ols_start": _stats([r.mse_oracle / r.mse_ols_start for r in strong_cells]),
                "delta_full_minus_ols_start": _stats([r.mse_full - r.mse_ols_start for r in strong_cells]),
                "recoverable_full": strong_rec,
                "stages": _summarize_stage_group(strong_cells, include_share=True),
            }
            strong_stage_recs = [st for cell in strong_cells for st in cell.stage_records]
            ranking = bc.rank_stage_drops(
                strong_stage_recs,
                noise_mean_full_vs_head_ratio=noise_ratio_mean,
            )
            ranking.pop("noise_mean_full_vs_head_ratio", None)
            ranking["noise_mean_full_vs_ols_start_ratio"] = noise_ratio_mean
            ranking["noise_control_metric"] = "ratio_full_vs_ols_start"
            stage_ranking = ranking

        by_group[group_key] = {
            "n_train": n_train,
            "n_nuisance": n_nuis,
            "n_nodes": 2 + n_nuis,
            "nuisance_regime": regime,
            "strong": strong_summary,
            "noise": noise_summary,
            "phase_b_stage_ranking": stage_ranking,
        }
    return {"by_cell_group": by_group}


@dataclass(frozen=True)
class BaselineEvidenceReference:
    paired_manifest_file: Path
    paired_csv_file: Path
    paired_predictions_file: Path
    bc_manifest_file: Path
    bc_stages_file: Path
    bc_decomposition_file: Path
    bc_dynamics_file: Path
    bc_predictions_file: Path
    expected_paired_manifest_sha256: str
    expected_bc_manifest_sha256: str
    expected_paired_helper_sha256: str
    expected_bc_helper_sha256: str
    pinned_paired_manifest_sha256: str = PINNED_PAIRED_MANIFEST_SHA256
    pinned_bc_manifest_sha256: str = PINNED_BC_MANIFEST_SHA256

    def __post_init__(self) -> None:
        for label, val in (
            ("expected_paired_manifest_sha256", self.expected_paired_manifest_sha256),
            ("expected_bc_manifest_sha256", self.expected_bc_manifest_sha256),
            ("expected_paired_helper_sha256", self.expected_paired_helper_sha256),
            ("expected_bc_helper_sha256", self.expected_bc_helper_sha256),
            ("pinned_paired_manifest_sha256", self.pinned_paired_manifest_sha256),
            ("pinned_bc_manifest_sha256", self.pinned_bc_manifest_sha256),
        ):
            _check_hex64(label, val)


@dataclass(frozen=True)
class LearnabilityProvenance:
    base_commit: str
    head_commit: str
    code_commit: str
    image_id: str
    plan_file: Path
    plan_sha256: str
    expected_synthetic_sha256: str
    expected_learnability_sha256: str
    expected_test_sha256: str
    expected_launcher_sha256: str
    approval_receipt_file: Path
    expected_receipt_sha256: str
    baseline_ref: BaselineEvidenceReference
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
        for label, digest in (
            ("plan_sha256", self.plan_sha256),
            ("expected_synthetic_sha256", self.expected_synthetic_sha256),
            ("expected_learnability_sha256", self.expected_learnability_sha256),
            ("expected_test_sha256", self.expected_test_sha256),
            ("expected_launcher_sha256", self.expected_launcher_sha256),
            ("expected_receipt_sha256", self.expected_receipt_sha256),
        ):
            _check_hex64(label, digest)


@dataclass(frozen=True)
class LearnabilityOutputs:
    learnability_csv: Path = DEFAULT_LEARNABILITY_CSV
    stages_csv: Path = DEFAULT_D_STAGES_CSV
    manifest: Path = DEFAULT_D_MANIFEST
    predictions: Path = DEFAULT_D_PREDICTIONS

    def __post_init__(self) -> None:
        resolved = (
            self.learnability_csv.resolve(),
            self.stages_csv.resolve(),
            self.manifest.resolve(),
            self.predictions.resolve(),
        )
        for path in resolved:
            if path in _PROTECTED_OUTPUTS:
                raise ValueError(f"refusing to overwrite protected existing artifact: {path}")
        if len(set(resolved)) != len(resolved):
            raise ValueError("Wave D output paths must all be distinct")
        if self.predictions.suffix != ".npz":
            raise ValueError(f"predictions path must end with .npz, got {self.predictions}")
        if any(path in _CANONICAL_OUTPUTS for path in resolved) and resolved != _CANONICAL_ROLE_PATHS:
            raise ValueError(
                "mixed or role-mismatched canonical Wave D output paths are forbidden; "
                "use all four canonical paths in their exact roles or four separate non-canonical paths",
            )
        if len({path.parent for path in resolved}) != 1:
            raise ValueError(
                "Wave D output paths must share the same parent directory so manifest basenames resolve unambiguously",
            )


def _validate_str_choices(label: str, values: Sequence[str], allowed: Sequence[str]) -> None:
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{label} must be non-empty and unique: {values!r}")
    for val in values:
        if val not in allowed:
            raise ValueError(f"unknown {label} entry {val!r}")


def _validate_int_tuple(label: str, values: Sequence[int], *, min_value: int) -> None:
    if not values or any(type(v) is not int or v < min_value for v in values) or len(set(values)) != len(values):
        raise ValueError(f"{label} must be non-empty unique ints >= {min_value}: {values!r}")


@dataclass(frozen=True)
class DRunSpec:
    provenance: LearnabilityProvenance
    conditions: tuple[str, ...] = D_CONDITIONS
    train_sizes: tuple[int, ...] = D_TRAIN_SIZES
    nuisance_counts: tuple[int, ...] = D_NUISANCE_COUNTS
    nuisance_regimes: tuple[str, ...] = D_NUISANCE_REGIMES
    seeds: tuple[int, ...] = D_SEEDS
    master_train_size: int = D_MASTER_TRAIN
    n_test: int = D_N_TEST
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG

    def __post_init__(self) -> None:
        _validate_str_choices("conditions", self.conditions, D_CONDITIONS)
        _validate_str_choices("nuisance_regimes", self.nuisance_regimes, D_NUISANCE_REGIMES)
        _validate_int_tuple("train_sizes", self.train_sizes, min_value=2)
        _validate_int_tuple("nuisance_counts", self.nuisance_counts, min_value=1)
        _validate_int_tuple("seeds", self.seeds, min_value=0)
        if type(self.master_train_size) is not int or self.master_train_size < max(self.train_sizes):
            raise ValueError(f"master_train_size must be >= max(train_sizes): {self.master_train_size!r}")
        if type(self.n_test) is not int or self.n_test < 1:
            raise ValueError(f"n_test must be a positive exact int: {self.n_test!r}")


CANONICAL_CELLS: tuple[DCellId, ...] = build_cell_grid()


def is_canonical_output(outputs: LearnabilityOutputs) -> bool:
    """Return True only when all four outputs match their exact canonical Wave D paths."""
    paths = (
        outputs.learnability_csv.resolve(),
        outputs.stages_csv.resolve(),
        outputs.manifest.resolve(),
        outputs.predictions.resolve(),
    )
    return paths == _CANONICAL_ROLE_PATHS


def is_canonical_grid(spec: DRunSpec) -> bool:
    """Return True only for the exact registered 120-cell, 436-master, 500-test, default-fit grid."""
    cells = build_cell_grid(
        conditions=spec.conditions,
        train_sizes=spec.train_sizes,
        nuisance_counts=spec.nuisance_counts,
        nuisance_regimes=spec.nuisance_regimes,
        seeds=spec.seeds,
    )
    return (
        len(cells) == 120
        and set(cells) == set(CANONICAL_CELLS)
        and spec.master_train_size == D_MASTER_TRAIN
        and spec.n_test == D_N_TEST
        and spec.cfg == syn.DEFAULT_FIT_CONFIG
    )


@dataclass(frozen=True)
class DVerificationContract:
    expected_cells: tuple[DCellId, ...]
    expected_n_test: int = D_N_TEST
    expected_y_test_sha256: Mapping[DCellId, str] = MappingProxyType({})
    expected_fold_combined_sha256: Mapping[DCellId, str] = MappingProxyType({})
    expected_test_set_sha256: Mapping[DCellId, str] = MappingProxyType({})
    canonical: bool = False


@dataclass(frozen=True)
class _SourcePaths:
    synthetic_path: Path
    learnability_path: Path
    test_path: Path
    launcher_path: Path


def _verify_live_provenance(
    prov: LearnabilityProvenance,
    paths: _SourcePaths,
) -> tuple[dict[str, str], dict[str, object]]:
    for label, path in (
        ("plan file", prov.plan_file),
        ("approval receipt file", prov.approval_receipt_file),
        ("test file", paths.test_path),
        ("launcher file", paths.launcher_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required {label} missing or unreadable in runner: {path}")

    checks = (
        ("plan_sha256", prov.plan_file, prov.plan_sha256),
        ("synthetic_script_sha256", paths.synthetic_path, prov.expected_synthetic_sha256),
        ("learnability_generator_runner_sha256", paths.learnability_path, prov.expected_learnability_sha256),
        ("test_sha256", paths.test_path, prov.expected_test_sha256),
        ("launcher_script_sha256", paths.launcher_path, prov.expected_launcher_sha256),
        ("approved_receipt_sha256", prov.approval_receipt_file, prov.expected_receipt_sha256),
    )
    actual: dict[str, str] = {}
    for label, path, expected in checks:
        digest = _file_sha256(path)
        if digest != expected:
            raise ValueError(f"provenance mismatch for {label} ({path}): actual={digest} != expected={expected}")
        actual[label] = digest

    git_verified = False
    if shutil.which("git") is not None:
        head_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=syn.PROJECT, capture_output=True, text=True, check=False)
        base_proc = subprocess.run(["git", "rev-parse", "origin/main"], cwd=syn.PROJECT, capture_output=True, text=True, check=False)
        if head_proc.returncode == 0 and base_proc.returncode == 0:
            if not head_proc.stdout.strip().startswith(prov.head_commit):
                raise ValueError(f"git HEAD mismatch: live={head_proc.stdout.strip()} != expected={prov.head_commit}")
            if not base_proc.stdout.strip().startswith(prov.base_commit):
                raise ValueError(f"git origin/main mismatch: live={base_proc.stdout.strip()} != expected={prov.base_commit}")
            git_verified = True

    return actual, {
        "plan_bytes_verified_in_runner": True,
        "code_and_test_hashes_verified_in_runner": True,
        "git_verified_in_runner": git_verified,
    }


def _verify_approval_receipt(
    prov: LearnabilityProvenance,
    actual_hashes: Mapping[str, str],
) -> None:
    """Compare all live reviewed plan/source/launcher/test/image/baseline digests against VAULT receipt."""
    receipt = json.loads(prov.approval_receipt_file.read_text())
    if not isinstance(receipt, Mapping):
        raise TypeError("approval receipt must be a JSON object")
    if receipt.get("wave") != "D" or receipt.get("status") != "approved":
        raise ValueError(
            f"approval receipt must have wave='D' and status='approved', got "
            f"wave={receipt.get('wave')!r}, status={receipt.get('status')!r}",
        )
    ref = prov.baseline_ref
    expected_fields = {
        "image_id": prov.image_id,
        "plan_sha256": actual_hashes["plan_sha256"],
        "synthetic_sha256": actual_hashes["synthetic_script_sha256"],
        "paired_sha256": ref.expected_paired_helper_sha256,
        "bc_leakdown_sha256": ref.expected_bc_helper_sha256,
        "learnability_sha256": actual_hashes["learnability_generator_runner_sha256"],
        "test_sha256": actual_hashes["test_sha256"],
        "launcher_sha256": actual_hashes["launcher_script_sha256"],
        "paired_manifest_sha256": ref.pinned_paired_manifest_sha256,
        "bc_manifest_sha256": ref.pinned_bc_manifest_sha256,
    }
    for key, live_val in expected_fields.items():
        if receipt.get(key) != live_val:
            raise ValueError(
                f"approval receipt mismatch for {key}: receipt={receipt.get(key)!r} != live={live_val!r}",
            )


def _verify_baseline_manifest_outputs(
    label: str,
    manifest: Mapping[str, object],
    files: Sequence[tuple[str, Path]],
    expected_common: Mapping[str, object],
) -> dict[str, str]:
    if manifest.get("status") != "complete":
        raise ValueError(f"{label} manifest must be complete, got {manifest.get('status')!r}")
    out_sha = manifest.get("output_sha256", {})
    if not isinstance(out_sha, Mapping):
        raise TypeError(f"{label} manifest missing output_sha256 mapping")
    digests: dict[str, str] = {}
    for key, path in files:
        if not path.is_file():
            raise FileNotFoundError(f"{label} reference artifact missing: {path}")
        digest = _file_sha256(path)
        if out_sha.get(key) != digest:
            raise ValueError(f"{label} artifact {key} hash disagrees with manifest: {digest} != {out_sha.get(key)!r}")
        digests[key] = digest
    for field, expected in expected_common.items():
        if manifest.get(field) != expected:
            raise ValueError(f"{label} {field} mismatch: manifest={manifest.get(field)!r} != current={expected!r}")
    return digests


def _verify_baseline_evidence(
    prov: LearnabilityProvenance,
    actual_hashes: Mapping[str, str],
) -> dict[str, object]:
    """Verify pinned Wave A-prime and Wave B+C evidence manifests, outputs, model hashes, and helpers."""
    ref = prov.baseline_ref
    if ref.expected_paired_manifest_sha256 != ref.pinned_paired_manifest_sha256:
        raise ValueError("expected_paired_manifest_sha256 does not match pinned Wave A-prime manifest")
    if ref.expected_bc_manifest_sha256 != ref.pinned_bc_manifest_sha256:
        raise ValueError("expected_bc_manifest_sha256 does not match pinned Wave B+C manifest")

    paired_helper_path = Path(paired.__file__).resolve()
    bc_helper_path = Path(bc.__file__).resolve()
    for label, path, expected in (
        ("paired_manifest_sha256", ref.paired_manifest_file, ref.pinned_paired_manifest_sha256),
        ("bc_manifest_sha256", ref.bc_manifest_file, ref.pinned_bc_manifest_sha256),
        ("paired_helper_sha256", paired_helper_path, ref.expected_paired_helper_sha256),
        ("bc_helper_sha256", bc_helper_path, ref.expected_bc_helper_sha256),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"baseline reference file missing: {path}")
        digest = _file_sha256(path)
        if digest != expected:
            raise ValueError(f"baseline provenance mismatch for {label} ({path}): actual={digest} != expected={expected}")

    p_man = json.loads(ref.paired_manifest_file.read_text())
    bc_man = json.loads(ref.bc_manifest_file.read_text())
    for label, manifest in (("A-prime", p_man), ("B+C", bc_man)):
        if not isinstance(manifest.get("model_source_sha256"), Mapping):
            raise ValueError(f"{label} manifest missing model_source_sha256")
    # These manifests are pinned above by file hash. Their model_source_sha256
    # is the v1 code that produced the D-066 record. The v2 network edits
    # src/abacus_core/model, and this check keeps the stored hashes so that
    # record stays byte-for-byte. A new Wave D manifest still stamps the
    # working tree (see the writer below).
    p_out = _verify_baseline_manifest_outputs(
        "A-prime",
        p_man,
        (("paired_csv", ref.paired_csv_file), ("paired_predictions_npz", ref.paired_predictions_file)),
        {
            "generator_script_sha256": actual_hashes["synthetic_script_sha256"],
            "runner_script_sha256": ref.expected_paired_helper_sha256,
            "model_source_sha256": p_man.get("model_source_sha256"),
            "image_id": prov.image_id,
        },
    )
    bc_out = _verify_baseline_manifest_outputs(
        "B+C",
        bc_man,
        (
            ("stages_csv", ref.bc_stages_file),
            ("decomposition_csv", ref.bc_decomposition_file),
            ("dynamics_csv", ref.bc_dynamics_file),
            ("bc_predictions_npz", ref.bc_predictions_file),
        ),
        {
            "generator_script_sha256": actual_hashes["synthetic_script_sha256"],
            "paired_helper_sha256": ref.expected_paired_helper_sha256,
            "runner_script_sha256": ref.expected_bc_helper_sha256,
            "model_source_sha256": bc_man.get("model_source_sha256"),
            "image_id": prov.image_id,
        },
    )
    if bc_man.get("paired_reference_sha256", {}).get("paired_manifest_json") != ref.pinned_paired_manifest_sha256:
        raise ValueError("B+C manifest paired_reference_sha256 does not reference pinned A-prime manifest")

    return {
        "comparable_directly": False,
        "reason": (
            "Wave A-prime and Wave B+C used N=30 (28 disconnected nodes) and a single 109+500 generator draw; "
            "Wave D uses N in {31, 7} (29 or 5 disconnected nodes) and a 436-row nested master + 500-row common "
            "held-out draw. Treat A-prime/B+C strictly as separately labeled baseline references."
        ),
        "a_prime": {
            "pinned_manifest_sha256": ref.pinned_paired_manifest_sha256,
            "paired_helper_sha256": ref.expected_paired_helper_sha256,
            "output_sha256": p_out,
            "strong_full_vs_ols_mean_ratio": p_man.get("summary", {}).get("strong", {}).get("ratio_full_vs_ols_start", {}).get("mean"),
            "strong_recoverable_mean": p_man.get("summary", {}).get("strong", {}).get("recoverable_full", {}).get("mean"),
            "noise_full_vs_ols_mean_ratio": p_man.get("summary", {}).get("noise", {}).get("ratio_full_vs_ols_start", {}).get("mean"),
        },
        "bc": {
            "pinned_manifest_sha256": ref.pinned_bc_manifest_sha256,
            "bc_helper_sha256": ref.expected_bc_helper_sha256,
            "output_sha256": bc_out,
            "phase_b_stage_ranking_status": bc_man.get("summary", {}).get("phase_b_stage_ranking", {}).get("status"),
            "phase_b_bottleneck_stages": bc_man.get("summary", {}).get("phase_b_stage_ranking", {}).get("bottleneck_stages"),
            "phase_c_strong_classification": bc_man.get("summary", {}).get("phase_c_strong_classification", {}).get("label"),
        },
    }


def _reserve_fresh_outputs(outputs: LearnabilityOutputs) -> None:
    created: list[Path] = []
    targets = (outputs.manifest, outputs.learnability_csv, outputs.stages_csv, outputs.predictions)
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            created.append(target)
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        raise


def _generation_paths(outputs: LearnabilityOutputs, generation: int) -> tuple[Path, Path, Path]:
    return (
        outputs.learnability_csv.parent / f".{outputs.learnability_csv.name}.gen{generation:03d}.csv",
        outputs.stages_csv.parent / f".{outputs.stages_csv.name}.gen{generation:03d}.csv",
        outputs.predictions.parent / f".{outputs.predictions.name}.gen{generation:03d}.npz",
    )


@dataclass(frozen=True)
class _DCheckpointState:
    learn_rows: Sequence[Mapping[str, object]]
    stage_rows: Sequence[Mapping[str, object]]
    pred_arrays: Mapping[str, np.ndarray]


def _read_disk_manifest(manifest_path: Path) -> dict[str, object] | None:
    try:
        parsed = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _commit_generation(
    outputs: LearnabilityOutputs,
    manifest: dict[str, object],
    state: _DCheckpointState,
    prev_gen: tuple[Path, Path, Path] | None,
) -> tuple[Path, Path, Path]:
    generation = len(state.learn_rows)
    gen_paths = _generation_paths(outputs, generation)
    gen_learn, gen_stages, gen_npz = gen_paths
    try:
        bc._write_csv(gen_learn, state.learn_rows)
        bc._write_csv(gen_stages, state.stage_rows)
        bc._write_predictions(gen_npz, state.pred_arrays)
        gen_hashes = {
            "learnability_csv": _file_sha256(gen_learn),
            "learnability_stages_csv": _file_sha256(gen_stages),
            "d_predictions_npz": _file_sha256(gen_npz),
        }
        candidate = {
            **manifest,
            "completed_runs": generation,
            "checkpoint_generation": generation,
            "checkpoint_files": {
                "learnability_csv": gen_learn.name,
                "learnability_stages_csv": gen_stages.name,
                "d_predictions_npz": gen_npz.name,
            },
            "output_sha256": gen_hashes,
        }
        bc._write_manifest(outputs.manifest, candidate)
        manifest.update(candidate)
    except BaseException:
        # Preserve files referenced by the on-disk manifest if interruption happened after replace.
        disk_man = _read_disk_manifest(outputs.manifest)
        published_gen = disk_man.get("checkpoint_generation") if disk_man is not None else None
        if published_gen != generation:
            for path in gen_paths:
                path.unlink(missing_ok=True)
        raise
    if prev_gen is not None:
        for path in prev_gen:
            path.unlink(missing_ok=True)
    return gen_paths


def _promote_generation(
    outputs: LearnabilityOutputs,
    committed: tuple[Path, Path, Path] | None,
) -> tuple[Path, Path, Path]:
    if committed is None:
        raise RuntimeError("no Wave D generation committed")
    bc._atomic_copy(committed[0], outputs.learnability_csv)
    bc._atomic_copy(committed[1], outputs.stages_csv)
    bc._atomic_copy(committed[2], outputs.predictions)
    return committed


def _learnability_csv_row(res: DCellResult, seconds: float) -> dict[str, object]:
    cid = res.cell_id
    return {
        "condition": cid.condition,
        "n_train": cid.n_train,
        "n_nuisance": cid.n_nuisance,
        "n_nodes": cid.n_nodes,
        "nuisance_regime": cid.nuisance_regime,
        "seed": cid.seed,
        "mse_ols_start": res.mse_ols_start,
        "mse_full": res.mse_full,
        "mse_oracle": res.mse_oracle,
        "ratio_full_vs_ols_start": res.mse_full / res.mse_ols_start,
        "ratio_oracle_vs_ols_start": res.mse_oracle / res.mse_ols_start,
        "delta_full_minus_ols_start": res.mse_full - res.mse_ols_start,
        "recoverable_full": "" if res.recoverable_full is None else res.recoverable_full,
        "recoverable_status": res.recoverable_status,
        "g_max_full": res.g_max_full,
        "init_model_sha256": res.init_model_sha256,
        "fold_combined_sha256": res.fold_fingerprint["combined"],
        "test_set_sha256": res.test_set_sha256,
        "seconds": round(seconds, 2),
    }


def _d_stage_csv_row(cid: DCellId, rec: bc.StageProbeRecord) -> dict[str, object]:
    return {
        "condition": cid.condition,
        "n_train": cid.n_train,
        "n_nuisance": cid.n_nuisance,
        "n_nodes": cid.n_nodes,
        "nuisance_regime": cid.nuisance_regime,
        "seed": cid.seed,
        "model_state": rec.model_state,
        "stage": rec.stage,
        "is_control": rec.is_control,
        "mse_stage": rec.mse_stage,
        "mse_ols_start": rec.mse_ols_start,
        "mse_oracle": rec.mse_oracle,
        "ratio_vs_ols_start": rec.ratio_vs_ols_start,
        "delta_vs_ols_start": rec.delta_vs_ols_start,
        "recoverable_share": "" if rec.recoverable_share is None else rec.recoverable_share,
        "recoverable_status": rec.recoverable_status,
        "selected_alpha": "" if rec.selected_alpha is None else rec.selected_alpha,
        "train_loo_mse": "" if rec.train_loo_mse is None else rec.train_loo_mse,
    }


def _record_cell_predictions(arrays: dict[str, np.ndarray], res: DCellResult) -> None:
    prefix = res.cell_id.cell_key
    arrays[f"{prefix}_y_test"] = np.asarray(res.y_test, dtype=np.float64)
    arrays[f"{prefix}_pred_ols_start"] = np.asarray(res.pred_ols_start, dtype=np.float64)
    arrays[f"{prefix}_pred_full"] = np.asarray(res.pred_full, dtype=np.float64)
    arrays[f"{prefix}_pred_oracle"] = np.asarray(res.pred_oracle, dtype=np.float64)
    for st in res.stage_records:
        arrays[f"{prefix}_stage_{st.model_state}_{st.stage}"] = np.asarray(st.pred_test, dtype=np.float64)


def _cell_id_from_row(row: Mapping[str, str]) -> DCellId:
    return DCellId(
        condition=row["condition"],
        n_train=int(row["n_train"]),
        n_nuisance=int(row["n_nuisance"]),
        nuisance_regime=row["nuisance_regime"],
        seed=int(row["seed"]),
    )


def _verify_cell_contract(
    cid: DCellId,
    row: Mapping[str, str],
    y: np.ndarray,
    contract: DVerificationContract,
) -> None:
    prefix = cid.cell_key
    if y.shape != (contract.expected_n_test,):
        raise RuntimeError(f"held-out row count mismatch for {prefix}: {y.shape} != ({contract.expected_n_test},)")
    exp_y_sha = contract.expected_y_test_sha256.get(cid)
    if exp_y_sha is None or _array_sha256(y) != exp_y_sha:
        raise RuntimeError(f"ordered y_test hash mismatch for {prefix}")
    exp_fp = contract.expected_fold_combined_sha256.get(cid)
    if exp_fp is None or row["fold_combined_sha256"] != exp_fp:
        raise RuntimeError(f"fold_combined_sha256 mismatch for {prefix}")
    exp_test_sha = contract.expected_test_set_sha256.get(cid)
    if exp_test_sha is None or row["test_set_sha256"] != exp_test_sha:
        raise RuntimeError(f"test_set_sha256 mismatch for {prefix}")


def _verify_cell_recoverable(
    cid: DCellId,
    row: Mapping[str, str],
    mses: tuple[float, float, float],
) -> None:
    m_ols, m_full, m_or = mses
    prefix = cid.cell_key
    if cid.condition == "noise":
        if row["recoverable_status"] != "not_applicable_noise" or row["recoverable_full"] != "":
            raise RuntimeError(f"noise row {prefix} must mark recoverable_status not_applicable_noise and leave share blank")
        return
    share = paired.recoverable_share(m_ols, m_full, m_or)
    if share is None:
        if row["recoverable_status"] != "undefined_nonpositive_gap" or row["recoverable_full"] != "":
            raise RuntimeError(f"non-positive gap row {prefix} must mark share undefined")
        return
    if row["recoverable_status"] != "defined":
        raise RuntimeError(f"recoverable_status mismatch for {prefix}: {row['recoverable_status']!r}")
    bc._assert_close(f"{prefix}.recoverable_full", float(row["recoverable_full"]), share)


def _verify_cell_row(
    row: Mapping[str, str],
    npz: np.lib.npyio.NpzFile,
    contract: DVerificationContract | None,
) -> tuple[DCellId, set[str]]:
    cid = _cell_id_from_row(row)
    if int(row["n_nodes"]) != cid.n_nodes:
        raise RuntimeError(f"n_nodes mismatch for {cid.cell_key}: {row['n_nodes']} != {cid.n_nodes}")
    prefix = cid.cell_key
    y_key = f"{prefix}_y_test"
    if y_key not in npz.files:
        raise RuntimeError(f"missing {y_key} in d-predictions archive")
    used_keys = {y_key}
    y = np.asarray(npz[y_key], dtype=np.float64)
    if contract is not None:
        _verify_cell_contract(cid, row, y, contract)

    mses: dict[str, float] = {}
    for key in _CELL_PRED_KEYS:
        arr_key = f"{prefix}_{key}"
        if arr_key not in npz.files:
            raise RuntimeError(f"missing {arr_key} in d-predictions archive")
        used_keys.add(arr_key)
        pred = np.asarray(npz[arr_key], dtype=np.float64)
        if pred.shape != y.shape:
            raise RuntimeError(f"forecast shape mismatch for {arr_key}")
        mses[key] = bc._mse(pred, y)

    m_ols, m_full, m_or = mses["pred_ols_start"], mses["pred_full"], mses["pred_oracle"]
    for col, expected in (
        ("mse_ols_start", m_ols),
        ("mse_full", m_full),
        ("mse_oracle", m_or),
        ("ratio_full_vs_ols_start", m_full / m_ols),
        ("ratio_oracle_vs_ols_start", m_or / m_ols),
        ("delta_full_minus_ols_start", m_full - m_ols),
    ):
        bc._assert_close(f"{prefix}.{col}", float(row[col]), expected)

    _verify_cell_recoverable(cid, row, (m_ols, m_full, m_or))
    return cid, used_keys


def _verify_d_stage_rows(
    rows: Sequence[dict[str, str]],
    npz: np.lib.npyio.NpzFile,
) -> tuple[set[tuple[DCellId, str, str]], set[str]]:
    seen_entries: set[tuple[DCellId, str, str]] = set()
    used_keys: set[str] = set()
    for row in rows:
        cid = _cell_id_from_row(row)
        if int(row["n_nodes"]) != cid.n_nodes:
            raise RuntimeError(f"stage n_nodes mismatch for {cid.cell_key}")
        entry = (cid, row["model_state"], row["stage"])
        if entry in seen_entries:
            raise RuntimeError(f"duplicate Wave D stage row: {entry!r}")
        seen_entries.add(entry)

        prefix = cid.cell_key
        y = np.asarray(npz[f"{prefix}_y_test"], dtype=np.float64)
        p_ols = np.asarray(npz[f"{prefix}_pred_ols_start"], dtype=np.float64)
        p_or = np.asarray(npz[f"{prefix}_pred_oracle"], dtype=np.float64)
        st_key = f"{prefix}_stage_{row['model_state']}_{row['stage']}"
        if st_key not in npz.files:
            raise RuntimeError(f"missing {st_key} in d-predictions archive")
        used_keys.add(st_key)
        p_st = np.asarray(npz[st_key], dtype=np.float64)
        if p_st.shape != y.shape:
            raise RuntimeError(f"stage forecast shape mismatch for {st_key}")

        m_st, m_ols, m_or = bc._mse(p_st, y), bc._mse(p_ols, y), bc._mse(p_or, y)
        bc._assert_close(f"{st_key}.mse_stage", float(row["mse_stage"]), m_st)
        bc._assert_close(f"{st_key}.mse_ols_start", float(row["mse_ols_start"]), m_ols)
        bc._assert_close(f"{st_key}.mse_oracle", float(row["mse_oracle"]), m_or)
        bc._assert_close(f"{st_key}.ratio_vs_ols_start", float(row["ratio_vs_ols_start"]), m_st / m_ols)
        bc._assert_close(f"{st_key}.delta_vs_ols_start", float(row["delta_vs_ols_start"]), m_st - m_ols)
        stage_row_view = {**row, "fold": cid.condition}
        bc._verify_stage_recoverable_and_meta(stage_row_view, st_key, (m_st, m_ols, m_or))
    return seen_entries, used_keys


def _assert_cell_stage_identities(prefix: str, npz: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(npz[f"{prefix}_y_test"], dtype=np.float64)
    ols = np.asarray(npz[f"{prefix}_pred_ols_start"], dtype=np.float64)
    full = np.asarray(npz[f"{prefix}_pred_full"], dtype=np.float64)
    oracle = np.asarray(npz[f"{prefix}_pred_oracle"], dtype=np.float64)

    b8_tr = np.asarray(npz[f"{prefix}_stage_trained_B8_forecast"], dtype=np.float64)
    b8_un = np.asarray(npz[f"{prefix}_stage_untrained_B8_forecast"], dtype=np.float64)
    b7_un = np.asarray(npz[f"{prefix}_stage_untrained_B7_g_cpi_raw"], dtype=np.float64)
    b0_tr = np.asarray(npz[f"{prefix}_stage_trained_B0_oracle_residual_control"], dtype=np.float64)
    b0_un = np.asarray(npz[f"{prefix}_stage_untrained_B0_oracle_residual_control"], dtype=np.float64)
    b1_tr = np.asarray(npz[f"{prefix}_stage_trained_B1_input"], dtype=np.float64)
    b1_un = np.asarray(npz[f"{prefix}_stage_untrained_B1_input"], dtype=np.float64)

    if not np.array_equal(b8_tr, full):
        raise RuntimeError(f"ordered forecast identity failed: {prefix} trained B8_forecast != pred_full")
    if not np.array_equal(b8_un, ols):
        raise RuntimeError(f"ordered forecast identity failed: {prefix} untrained B8_forecast != pred_ols_start")
    if not np.array_equal(b7_un, ols):
        raise RuntimeError(f"ordered forecast identity failed: {prefix} untrained B7_g_cpi_raw != pred_ols_start")
    if not np.allclose(b0_tr, oracle, rtol=1e-10, atol=1e-10) or not np.array_equal(b0_tr, b0_un):
        raise RuntimeError(f"ordered forecast identity failed: {prefix} B0_oracle_residual_control != pred_oracle")
    if not np.array_equal(b1_tr, b1_un):
        raise RuntimeError(f"ordered forecast identity failed: {prefix} trained B1_input != untrained B1_input")
    return y, ols, oracle


def _verify_d_forecast_and_invariance_identities(
    seen_cells: set[DCellId],
    test_sha_by_cell: Mapping[DCellId, str],
    npz: np.lib.npyio.NpzFile,
) -> None:
    """Enforce per-cell stage identities, common-test identity across B, and core invariance across nuisance."""
    ref_test_sha_by_master: dict[str, str] = {}
    ref_y_by_cond_seed: dict[tuple[str, int], np.ndarray] = {}
    ref_ols_or_by_cbs: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}

    for cid in sorted(seen_cells, key=lambda c: c.cell_key):
        prefix = cid.cell_key
        y, ols, oracle = _assert_cell_stage_identities(prefix, npz)

        tsha = test_sha_by_cell[cid]
        if cid.master_key not in ref_test_sha_by_master:
            ref_test_sha_by_master[cid.master_key] = tsha
        elif tsha != ref_test_sha_by_master[cid.master_key]:
            raise RuntimeError(f"common held-out test_set_sha256 drifted across B for {cid.master_key}")

        cs_key = (cid.condition, cid.seed)
        if cs_key not in ref_y_by_cond_seed:
            ref_y_by_cond_seed[cs_key] = y
        elif not np.array_equal(y, ref_y_by_cond_seed[cs_key]):
            raise RuntimeError(f"core held-out y_test invariance failed for {prefix}")

        cbs_key = (cid.condition, cid.n_train, cid.seed)
        if cbs_key not in ref_ols_or_by_cbs:
            ref_ols_or_by_cbs[cbs_key] = (ols, oracle)
        else:
            ref_ols, ref_or = ref_ols_or_by_cbs[cbs_key]
            if not np.array_equal(ols, ref_ols) or not np.array_equal(oracle, ref_or):
                raise RuntimeError(f"core OLS-start/oracle invariance failed across nuisance for {prefix}")


def _verify_contract_sets(
    seen_cells: set[DCellId],
    seen_stages: set[tuple[DCellId, str, str]],
    row_counts: tuple[int, int],
    contract: DVerificationContract,
) -> None:
    req_cells = set(contract.expected_cells)
    if contract.canonical and (
        contract.expected_n_test != D_N_TEST
        or req_cells != set(CANONICAL_CELLS)
        or len(seen_cells) != 120
        or row_counts[0] != 120
        or len(seen_stages) != 2400
        or row_counts[1] != 2400
    ):
        raise RuntimeError(
            f"canonical Wave D verification failed: cells={len(seen_cells)}/120, "
            f"stages={len(seen_stages)}/2400, n_test={contract.expected_n_test}/500",
        )
    if seen_cells != req_cells:
        missing = sorted(c.cell_key for c in req_cells - seen_cells)[:5]
        extra_c = sorted(c.cell_key for c in seen_cells - req_cells)[:5]
        raise RuntimeError(f"Wave D cell set mismatch: missing={missing}, extra={extra_c}")
    req_stages = {
        (cid, mode, stage)
        for cid in req_cells
        for mode in ("trained", "untrained")
        for stage in bc.ALL_STAGES
    }
    if seen_stages != req_stages:
        missing_s = sorted(f"{c.cell_key}/{m}/{s}" for c, m, s in req_stages - seen_stages)[:5]
        extra_s = sorted(f"{c.cell_key}/{m}/{s}" for c, m, s in seen_stages - req_stages)[:5]
        raise RuntimeError(f"Wave D stage identity set mismatch: missing={missing_s}, extra={extra_s}")


def verify_d_outputs(
    outputs: LearnabilityOutputs,
    contract: DVerificationContract | None = None,
) -> dict[str, int]:
    """Reload Wave D CSVs/NPZ and audit all cells, ordered held-out rows/forecasts, and invariances."""
    with outputs.learnability_csv.open(newline="") as fh:
        learn_rows = list(csv.DictReader(fh))
    with outputs.stages_csv.open(newline="") as fh:
        stage_rows = list(csv.DictReader(fh))
    if not learn_rows or not stage_rows:
        raise RuntimeError("Wave D CSV outputs must be non-empty")
    if contract is not None and contract.canonical and (
        contract.expected_n_test != D_N_TEST
        or set(contract.expected_cells) != set(CANONICAL_CELLS)
        or len(learn_rows) != 120
        or len(stage_rows) != 2400
    ):
        raise RuntimeError(
            f"canonical Wave D verification failed: learn_rows={len(learn_rows)}/120, "
            f"stage_rows={len(stage_rows)}/2400, n_test={contract.expected_n_test}/500",
        )

    with np.load(outputs.predictions, allow_pickle=False) as npz:
        seen_cells: set[DCellId] = set()
        used_keys: set[str] = set()
        test_sha_by_cell: dict[DCellId, str] = {}
        for row in learn_rows:
            cid, keys = _verify_cell_row(row, npz, contract)
            if cid in seen_cells:
                raise RuntimeError(f"duplicate Wave D cell row: {cid.cell_key}")
            seen_cells.add(cid)
            test_sha_by_cell[cid] = row["test_set_sha256"]
            used_keys.update(keys)

        seen_stages, stage_keys = _verify_d_stage_rows(stage_rows, npz)
        used_keys.update(stage_keys)
        if contract is not None:
            _verify_contract_sets(seen_cells, seen_stages, (len(learn_rows), len(stage_rows)), contract)
        if set(npz.files) != used_keys:
            extra = sorted(set(npz.files) - used_keys)
            raise RuntimeError(f"unexpected keys in d-predictions archive: {extra[:5]}")

        _verify_d_forecast_and_invariance_identities(seen_cells, test_sha_by_cell, npz)

    return {"learnability": len(learn_rows), "stages": len(stage_rows)}


@dataclass(frozen=True)
class _PreflightGrid:
    cells: tuple[DCellId, ...]
    master_test_fingerprints: dict[str, dict[str, str]]
    master_core_fingerprints: dict[str, dict[str, str]]
    cell_fold_fingerprints: dict[str, dict[str, str]]


def _preflight_hash_grid(spec: DRunSpec) -> _PreflightGrid:
    """Validate nesting, common test, and core invariance while retaining SHA-256 hashes only."""
    cells = build_cell_grid(
        conditions=spec.conditions,
        train_sizes=spec.train_sizes,
        nuisance_counts=spec.nuisance_counts,
        nuisance_regimes=spec.nuisance_regimes,
        seeds=spec.seeds,
    )
    master_test_fps: dict[str, dict[str, str]] = {}
    master_core_fps: dict[str, dict[str, str]] = {}
    cell_fps: dict[str, dict[str, str]] = {}
    split = SplitSizes(spec.master_train_size, spec.n_test)

    for cond in spec.conditions:
        for seed in spec.seeds:
            core_ref: dict[str, str] | None = None
            for n_nuis in spec.nuisance_counts:
                for regime in spec.nuisance_regimes:
                    master = make_learnability_master(
                        seed, cond, n_nuisance=n_nuis, nuisance_regime=regime, split=split,
                    )
                    if core_ref is None:
                        core_ref = master.core_fingerprint
                    elif master.core_fingerprint != core_ref:
                        raise ValueError(
                            f"core invariance violation for {cond} seed {seed} "
                            f"(n_nuisance={n_nuis}, regime={regime})",
                        )
                    m_key = f"{cond}_nuis{n_nuis}_{regime}_seed{seed}"
                    master_test_fps[m_key] = master.test_fingerprint
                    master_core_fps[m_key] = master.core_fingerprint
                    by_b = {n_tr: slice_train_prefix(master, n_tr) for n_tr in spec.train_sizes}
                    verify_master_nesting(master, by_b)
                    for n_tr, fold in by_b.items():
                        cid = DCellId(cond, n_tr, n_nuis, regime, seed)
                        cell_fps[cid.cell_key] = syn.fold_fingerprint(fold)

    return _PreflightGrid(
        cells=cells,
        master_test_fingerprints=master_test_fps,
        master_core_fingerprints=master_core_fps,
        cell_fold_fingerprints=cell_fps,
    )


def _regenerate_and_verify_master(
    spec: DRunSpec,
    preflight: _PreflightGrid,
    key: tuple[str, int, str, int],
) -> LearnabilityMaster:
    cond, n_nuis, regime, seed = key
    m_key = f"{cond}_nuis{n_nuis}_{regime}_seed{seed}"
    master = make_learnability_master(
        seed,
        cond,
        n_nuisance=n_nuis,
        nuisance_regime=regime,
        split=SplitSizes(spec.master_train_size, spec.n_test),
    )
    if master.test_fingerprint != preflight.master_test_fingerprints[m_key]:
        raise RuntimeError(f"preflight master test fingerprint mismatch on regeneration for {m_key}")
    if master.core_fingerprint != preflight.master_core_fingerprints[m_key]:
        raise RuntimeError(f"preflight master core fingerprint mismatch on regeneration for {m_key}")
    return master


@dataclass(frozen=True)
class _ManifestInputs:
    hashes: Mapping[str, str]
    verification: Mapping[str, object]
    baseline_ref_summary: Mapping[str, object]
    preflight: _PreflightGrid
    canonical: bool


def _initial_d_manifest(spec: DRunSpec, data: _ManifestInputs) -> dict[str, object]:
    cfg, prov = spec.cfg, spec.provenance
    return {
        "experiment": "Amendment A Wave D: learnability curve (sample size, nuisance count, and persistence/correlation)",
        "canonical_publication": data.canonical,
        "status": "running",
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_utc": None,
        "interrupted_utc": None,
        "error": None,
        "elapsed_seconds_total": None,
        "completed_runs": 0,
        "expected_runs": len(data.preflight.cells),
        "checkpoint_generation": 0,
        "checkpoint_files": {},
        "current_run": None,
        "branch": "diag/d066-leakdown",
        "base_commit": prov.base_commit,
        "head_commit": prov.head_commit,
        "code_commit": prov.code_commit,
        "plan_file": str(prov.plan_file),
        "plan_sha256": data.hashes["plan_sha256"],
        "approved_receipt_sha256": data.hashes["approved_receipt_sha256"],
        "learnability_generator_runner_sha256": data.hashes["learnability_generator_runner_sha256"],
        "synthetic_script_sha256": data.hashes["synthetic_script_sha256"],
        "paired_helper_sha256": prov.baseline_ref.expected_paired_helper_sha256,
        "bc_helper_sha256": prov.baseline_ref.expected_bc_helper_sha256,
        "launcher_script_sha256": data.hashes["launcher_script_sha256"],
        "test_sha256": data.hashes["test_sha256"],
        "baseline_reference_not_comparable_directly": dict(data.baseline_ref_summary),
        "model_source_sha256": bc._model_source_hashes(),
        "provenance_verification": dict(data.verification),
        "image": prov.image,
        "image_id": prov.image_id,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "generator_assumptions": list(D_GENERATOR_ASSUMPTIONS),
        "config": {
            "conditions": list(spec.conditions),
            "train_sizes": list(spec.train_sizes),
            "master_train_size": spec.master_train_size,
            "n_test": spec.n_test,
            "nuisance_counts": list(spec.nuisance_counts),
            "total_node_counts": [2 + n for n in spec.nuisance_counts],
            "nuisance_regimes": list(spec.nuisance_regimes),
            "nuisance_rho": D_NUISANCE_RHO,
            "nuisance_pairwise_corr": D_NUISANCE_PAIRWISE_CORR,
            "seeds": list(spec.seeds),
            "T": syn.T,
            "H": syn.H,
            "FEATURES": syn.FEATURES,
            "HORIZON": syn.HORIZON,
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "linear_head_lr_ratio": training.LINEAR_HEAD_LR_RATIO,
            "linear_head_weight_decay": training.LINEAR_HEAD_WEIGHT_DECAY,
            "dropout": cfg.dropout,
            "hidden": cfg.hidden,
            "ridge_alphas": list(bc.RIDGE_ALPHAS),
            "primary_stage_path": list(bc.PRIMARY_STAGE_PATH),
        },
        "master_test_fingerprints": dict(data.preflight.master_test_fingerprints),
        "master_core_fingerprints": dict(data.preflight.master_core_fingerprints),
        "cell_fold_fingerprints": dict(data.preflight.cell_fold_fingerprints),
        "audit_row_counts": {},
        "output_sha256": {},
        "summary": {},
        "real_data_read": False,
        "historical_d066_match_claimed": False,
    }


def _run_d_cells(
    outputs: LearnabilityOutputs,
    log: Callable[[str], None],
    spec: DRunSpec,
    preflight: _PreflightGrid,
    manifest: dict[str, object],
) -> tuple[list[DCellResult], tuple[Path, Path, Path] | None]:
    results: list[DCellResult] = []
    learn_rows: list[dict[str, object]] = []
    stage_rows: list[dict[str, object]] = []
    pred_arrays: dict[str, np.ndarray] = {}
    committed: tuple[Path, Path, Path] | None = None

    master_order: list[tuple[str, int, str, int]] = []
    seen_masters: set[tuple[str, int, str, int]] = set()
    for cid in preflight.cells:
        mk = (cid.condition, cid.n_nuisance, cid.nuisance_regime, cid.seed)
        if mk not in seen_masters:
            seen_masters.add(mk)
            master_order.append(mk)

    for mk in master_order:
        cond, n_nuis, regime, seed = mk
        master = _regenerate_and_verify_master(spec, preflight, mk)
        for n_tr in spec.train_sizes:
            cid = DCellId(cond, n_tr, n_nuis, regime, seed)
            fold = slice_train_prefix(master, n_tr)
            if syn.fold_fingerprint(fold) != preflight.cell_fold_fingerprints[cid.cell_key]:
                raise RuntimeError(f"preflight cell fold fingerprint mismatch on regeneration for {cid.cell_key}")
            manifest["current_run"] = cid.cell_key
            bc._write_manifest(outputs.manifest, manifest)

            t_cell = time.monotonic()
            res = fit_d_cell(cid, fold, spec.cfg)
            dt = time.monotonic() - t_cell
            results.append(res)
            _record_cell_predictions(pred_arrays, res)
            learn_rows.append(_learnability_csv_row(res, dt))
            stage_rows.extend(_d_stage_csv_row(cid, st) for st in res.stage_records)
            committed = _commit_generation(
                outputs,
                manifest,
                _DCheckpointState(learn_rows, stage_rows, pred_arrays),
                committed,
            )
            ratio = res.mse_full / res.mse_ols_start
            share_txt = "NA" if res.recoverable_full is None else f"{res.recoverable_full:.4f}"
            log(f"d {cid.cell_key} full/ols={ratio:.4f} share={share_txt} elapsed={dt:.1f}s")
    return results, committed


def _record_interrupted_manifest(
    manifest_path: Path,
    in_memory: Mapping[str, object],
    t0: float,
    exc: BaseException,
) -> None:
    """Recover on-disk manifest state and preserve already-published terminal status."""
    disk_man = _read_disk_manifest(manifest_path)
    if disk_man is not None and disk_man.get("status") in ("complete", "complete_noncanonical"):
        return
    disk_gen = disk_man.get("checkpoint_generation") if disk_man is not None else None
    mem_gen = in_memory.get("checkpoint_generation")
    use_disk = (
        disk_man is not None
        and type(disk_gen) is int
        and (type(mem_gen) is not int or disk_gen >= mem_gen)
    )
    base = dict(disk_man) if use_disk and disk_man is not None else dict(in_memory)
    base["status"] = "interrupted"
    base["interrupted_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    base["elapsed_seconds_total"] = round(time.monotonic() - t0, 2)
    base["error"] = f"{type(exc).__name__}: {exc}"
    bc._write_manifest(manifest_path, base)


def run_d(
    outputs: LearnabilityOutputs,
    log: Callable[[str], None],
    spec: DRunSpec,
    *,
    test_path: Path | None = None,
) -> list[DCellResult]:
    """Run Wave D grid with canonical/receipt/baseline checks, streaming masters, checkpoints, and audit."""
    canonical = is_canonical_output(outputs)
    if canonical and not is_canonical_grid(spec):
        raise ValueError(
            "refusing to publish non-canonical Wave D grid to canonical output paths; "
            "use separate non-canonical output files for reduced or override runs",
        )

    hashes, verification = _verify_live_provenance(
        spec.provenance,
        _SourcePaths(
            synthetic_path=Path(syn.__file__).resolve(),
            learnability_path=Path(__file__).resolve(),
            test_path=DEFAULT_D_TEST_PATH if test_path is None else test_path,
            launcher_path=DEFAULT_D_LAUNCHER_PATH,
        ),
    )
    baseline_summary = _verify_baseline_evidence(spec.provenance, hashes)
    verification["baseline_a_prime_and_bc_verified_prefit"] = True
    _verify_approval_receipt(spec.provenance, hashes)
    verification["approval_receipt_verified_in_runner"] = True

    preflight = _preflight_hash_grid(spec)
    verification["nesting_common_test_and_core_invariance_verified_prefit"] = True
    _reserve_fresh_outputs(outputs)

    prefit_y_hashes = {cid: preflight.cell_fold_fingerprints[cid.cell_key]["y_test"] for cid in preflight.cells}
    prefit_combined_hashes = {cid: preflight.cell_fold_fingerprints[cid.cell_key]["combined"] for cid in preflight.cells}
    prefit_test_hashes = {cid: preflight.master_test_fingerprints[cid.master_key]["combined"] for cid in preflight.cells}

    manifest = _initial_d_manifest(
        spec,
        _ManifestInputs(hashes, verification, baseline_summary, preflight, canonical),
    )
    bc._write_manifest(outputs.manifest, manifest)

    t0 = time.monotonic()
    try:
        results, committed = _run_d_cells(outputs, log, spec, preflight, manifest)
        promoted = _promote_generation(outputs, committed)
        contract = DVerificationContract(
            expected_cells=preflight.cells,
            expected_n_test=spec.n_test,
            expected_y_test_sha256=prefit_y_hashes,
            expected_fold_combined_sha256=prefit_combined_hashes,
            expected_test_set_sha256=prefit_test_hashes,
            canonical=canonical,
        )
        row_counts = verify_d_outputs(outputs, contract)
        final_status = "complete" if canonical and is_canonical_grid(spec) else "complete_noncanonical"
        final_manifest = {
            **manifest,
            "current_run": None,
            "audit_row_counts": row_counts,
            "checkpoint_files": {
                "learnability_csv": outputs.learnability_csv.name,
                "learnability_stages_csv": outputs.stages_csv.name,
                "d_predictions_npz": outputs.predictions.name,
            },
            "output_sha256": {
                "learnability_csv": _file_sha256(outputs.learnability_csv),
                "learnability_stages_csv": _file_sha256(outputs.stages_csv),
                "d_predictions_npz": _file_sha256(outputs.predictions),
            },
            "status": final_status,
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds_total": round(time.monotonic() - t0, 2),
            "summary": summarize_d(results),
        }
        bc._write_manifest(outputs.manifest, final_manifest)
        manifest.update(final_manifest)
        for path in promoted:
            path.unlink(missing_ok=True)
    except BaseException as exc:
        _record_interrupted_manifest(outputs.manifest, manifest, t0, exc)
        raise
    return results


def _log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Amendment A Wave D learnability curve generator and runner",
        allow_abbrev=False,
    )
    parser.add_argument("--out-learnability", type=Path, default=DEFAULT_LEARNABILITY_CSV)
    parser.add_argument("--out-stages", type=Path, default=DEFAULT_D_STAGES_CSV)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_D_MANIFEST)
    parser.add_argument("--out-predictions", type=Path, default=DEFAULT_D_PREDICTIONS)
    parser.add_argument("--conditions", nargs="+", default=list(D_CONDITIONS))
    parser.add_argument("--train-sizes", nargs="+", type=int, default=list(D_TRAIN_SIZES))
    parser.add_argument("--nuisance-counts", nargs="+", type=int, default=list(D_NUISANCE_COUNTS))
    parser.add_argument("--nuisance-regimes", nargs="+", default=list(D_NUISANCE_REGIMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(D_SEEDS))
    parser.add_argument("--master-train-size", type=int, default=D_MASTER_TRAIN)
    parser.add_argument("--n-test", type=int, default=D_N_TEST)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--head-commit", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--image", default="abacus-v5-contract-check")
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--expected-synthetic-sha256", required=True)
    parser.add_argument("--expected-learnability-sha256", required=True)
    parser.add_argument("--expected-test-sha256", required=True)
    parser.add_argument("--expected-launcher-sha256", required=True)
    parser.add_argument("--approved-receipt", type=Path, required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--paired-manifest", type=Path, required=True)
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument("--paired-predictions", type=Path, required=True)
    parser.add_argument("--bc-manifest", type=Path, required=True)
    parser.add_argument("--bc-stages", type=Path, required=True)
    parser.add_argument("--bc-decomposition", type=Path, required=True)
    parser.add_argument("--bc-dynamics", type=Path, required=True)
    parser.add_argument("--bc-predictions", type=Path, required=True)
    parser.add_argument("--expected-paired-manifest-sha256", required=True)
    parser.add_argument("--expected-bc-manifest-sha256", required=True)
    parser.add_argument("--expected-paired-helper-sha256", required=True)
    parser.add_argument("--expected-bc-helper-sha256", required=True)
    args = parser.parse_args(argv)

    outputs = LearnabilityOutputs(
        learnability_csv=args.out_learnability,
        stages_csv=args.out_stages,
        manifest=args.out_manifest,
        predictions=args.out_predictions,
    )
    spec = DRunSpec(
        provenance=LearnabilityProvenance(
            base_commit=args.base_commit,
            head_commit=args.head_commit,
            code_commit=args.code_commit,
            image=args.image,
            image_id=args.image_id,
            plan_file=args.plan_file,
            plan_sha256=args.plan_sha256,
            expected_synthetic_sha256=args.expected_synthetic_sha256,
            expected_learnability_sha256=args.expected_learnability_sha256,
            expected_test_sha256=args.expected_test_sha256,
            expected_launcher_sha256=args.expected_launcher_sha256,
            approval_receipt_file=args.approved_receipt,
            expected_receipt_sha256=args.expected_receipt_sha256,
            baseline_ref=BaselineEvidenceReference(
                paired_manifest_file=args.paired_manifest,
                paired_csv_file=args.paired_csv,
                paired_predictions_file=args.paired_predictions,
                bc_manifest_file=args.bc_manifest,
                bc_stages_file=args.bc_stages,
                bc_decomposition_file=args.bc_decomposition,
                bc_dynamics_file=args.bc_dynamics,
                bc_predictions_file=args.bc_predictions,
                expected_paired_manifest_sha256=args.expected_paired_manifest_sha256,
                expected_bc_manifest_sha256=args.expected_bc_manifest_sha256,
                expected_paired_helper_sha256=args.expected_paired_helper_sha256,
                expected_bc_helper_sha256=args.expected_bc_helper_sha256,
            ),
        ),
        conditions=tuple(args.conditions),
        train_sizes=tuple(args.train_sizes),
        nuisance_counts=tuple(args.nuisance_counts),
        nuisance_regimes=tuple(args.nuisance_regimes),
        seeds=tuple(args.seeds),
        master_train_size=args.master_train_size,
        n_test=args.n_test,
    )
    syn.configure_cpu()
    run_d(outputs, _log, spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
