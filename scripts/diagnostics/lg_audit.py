"""Independent numpy-only auditor for published light-graph bundles (plan T9, A1, A3).

Imports only the Python standard library and NumPy — never ``lg_experiment`` or PyTorch.
Recomputes every forecast-derived metric, gate verdict, and A1 summary strictly from
``arrays.npz``, ``folds.csv``, ``rows.csv``, and ``manifest.json``.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import cast

import numpy as np

__all__ = (
    "AuditError",
    "AuditReport",
    "audit_bundle",
    "main",
)

NOISE_MAX = 1.02
X_NOISE_MAX = 1.035
NOISE_PAIRED_TOL = 0.01
LIFT_MIN = 0.05
NO_HARM = -0.02
SEEDS_POSITIVE_MIN = 8
CUT_MAX = 0.02

_EXPECTED_THRESHOLDS: dict[str, float | int] = {
    "NOISE_MAX": NOISE_MAX,
    "X_NOISE_MAX": X_NOISE_MAX,
    "NOISE_PAIRED_TOL": NOISE_PAIRED_TOL,
    "LIFT_MIN": LIFT_MIN,
    "NO_HARM": NO_HARM,
    "SEEDS_POSITIVE_MIN": SEEDS_POSITIVE_MIN,
    "CUT_MAX": CUT_MAX,
}

_GENERATORS_ORDER: tuple[str, ...] = ("known1hop", "twohop", "falseedge", "screened")
_REGIMES: tuple[str, ...] = ("noise", "moderate", "strong")
_CONFIRM_SEEDS: tuple[int, ...] = tuple(range(11, 21))
_DEV_SEEDS: tuple[int, ...] = (5, 6)
_FULL_T1_CELL_NAMES: tuple[str, ...] = (
    "A00",
    "A0M",
    "A0R",
    "A0W",
    "A0S",
    "A0H",
    "A10",
    "A01",
    "A11",
    "A11v",
    "A11g",
    "A1M",
    "R1",
    "G00",
    "Gq10",
    "G20",
    "G10",
    "G1X",
    "G01",
    "G11",
    "P11",
    "PL0",
    "S-d32",
    "S-h2",
    "S-b2",
    "S-ea",
    "S-direct",
    "S-anchor",
    "S-mlp",
)
_FULL_T1_REGISTRY_SHA256 = "6a0064c1a6a83532f52ca06a6f3100b8ecd90ef3edb6ea35fbeea93407671191"
_PROD_N_TRAIN = 109
_PROD_N_TEST = 500
_PROD_FIT_CONFIG: Mapping[str, object] = {
    "epochs": 20,
    "lr": 0.003,
    "weight_decay": 0.1,
    "dropout": 0.1,
    "hidden": 16,
}
_VALID_STATUSES = frozenset({"ok", "failed_nonfinite", "failed_error"})
_OK_ARRAYS: tuple[str, ...] = ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated")
_FAILED_ARRAYS: tuple[str, ...] = ("y_test", "pred_ols_start", "pred_oracle")
_BUNDLE_FILES: tuple[str, ...] = ("rows.csv", "folds.csv", "arrays.npz", "summary.csv", "summary.md")
_DIAG_COLS: tuple[str, ...] = (
    "diag_rgat_skip_ratio",
    "diag_edge_effect_ratio",
    "diag_null_attn_mass",
    "diag_c_raw",
    "diag_c",
    "diag_gamma",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
)
_SUMMARY_TABLE1_COLS: tuple[str, ...] = (
    "cell",
    "registry",
    "status",
    "control",
    "generator",
    "regime",
    "applicability",
    "seeds_total",
    "seeds_ok",
    "seeds_failed",
    "mean_ratio",
    "mean_share",
    "share_valid_seeds",
    "mean_delta_ratio",
    "mean_delta_share",
    "delta_share_seeds_pos",
    "gate_N1",
    "gate_N2",
    "gate_L_strong",
    "gate_H_moderate",
    "gate_Path",
    "gate_Bypass",
    "legacy_candidate",
    "gate_X_M",
    "gate_X_S",
    "gate_X_N",
    "exploratory_supported",
    "criterion_changed_post_result",
    "confirmatory",
)
_SUMMARY_TABLE2_COLS: tuple[str, ...] = (
    "contrast_id",
    "claim",
    "generator",
    "regime",
    "mode",
    "pairs",
    "verdict",
)

(
    _V_PASS,
    _V_FAIL,
    _V_NOT_EVAL,
    _V_FAILED_FIT,
    _V_UNEVAL_DEV,
    _V_UNEVAL_INC,
    _V_NA,
) = (
    "pass",
    "fail",
    "not_evaluable",
    "failed_fit",
    "unevaluated_dev",
    "unevaluated_incomplete",
    "not_applicable",
)

type RowKey = tuple[str, str, str, int, str, str]


class AuditError(RuntimeError):
    """Raised when a published bundle fails any independent integrity or recomputation check."""


@dataclass(frozen=True)
class AuditReport:
    """Verified summary returned by ``audit_bundle``."""

    bundle_dir: Path
    publication_status: str
    n_rows: int
    n_folds: int
    verdicts: dict[str, dict[str, object]]


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _exact_mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _fmt_float(val: float | None) -> str:
    if val is None:
        return ""
    fval = float(val)
    return repr(0.0 if fval == 0.0 else fval)


def _fmt_bool(val: bool) -> str:
    return "true" if val else "false"


def _fmt_opt_int(val: int | None) -> str:
    return "" if val is None else str(int(val))


def _array_key(key: RowKey, arr_name: str) -> str:
    reg_name, gen, regime, seed, cell, cut = key
    return f"{reg_name}__{gen}__{regime}__seed{seed}__{cell}__{cut}__{arr_name}"


def _mse(pred: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return float(np.mean(diff * diff))


def _recoverable_share(mse_ols: float, mse_pred: float, mse_oracle: float) -> float | None:
    gap = mse_ols - mse_oracle
    if not (math.isfinite(gap) and math.isfinite(mse_pred)) or gap <= 0.0:
        return None
    return (mse_ols - mse_pred) / gap


def _control_for_spec(spec: Mapping[str, object], generator: str) -> str | None:
    ctrl = spec.get("control")
    if ctrl is None or isinstance(ctrl, str):
        return ctrl
    mapping = {str(pair[0]): str(pair[1]) for pair in cast(Sequence[Sequence[object]], ctrl)}
    if generator not in mapping:
        raise AuditError(f"cell {spec['name']!r} has no control for {generator!r}")
    return mapping[generator]


def _parse_incomplete_count(pub_status: str, prefix: str) -> int:
    rest = pub_status.removeprefix(f"{prefix} ")
    parts = rest.split("/")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise AuditError(f"malformed incomplete publication_status {pub_status!r}")
    k, total = int(parts[0]), int(parts[1])
    if total != len(_CONFIRM_SEEDS) or not (2 <= k < total):
        raise AuditError(f"invalid incomplete seed count in {pub_status!r}")
    return k


def _require_exclusive_marker(bundle_dir: Path, required: str) -> None:
    all_markers = ("COMPLETE", "FIXTURE_COMPLETE", "INCOMPLETE")
    if not (bundle_dir / required).is_file():
        raise AuditError(f"missing {required} marker in {bundle_dir}")
    for other in all_markers:
        if other != required and (bundle_dir / other).exists():
            raise AuditError(f"conflicting marker {other} alongside {required} in {bundle_dir}")


_COMPLETE_STATUS_RULES: Mapping[str, tuple[bool, tuple[int, ...], str]] = {
    "COMPLETE": (True, _CONFIRM_SEEDS, "COMPLETE"),
    "DEV_COMPLETE": (True, _DEV_SEEDS, "COMPLETE"),
    "FIXTURE_COMPLETE": (False, _CONFIRM_SEEDS, "FIXTURE_COMPLETE"),
    "FIXTURE_DEV_COMPLETE": (False, _DEV_SEEDS, "FIXTURE_COMPLETE"),
}


def _manifest_is_official(manifest: Mapping[str, object]) -> bool:
    registry = cast(Sequence[Mapping[str, object]], manifest.get("registry", ()))
    n_train = manifest.get("n_train")
    n_test = manifest.get("n_test")
    fit_cfg = manifest.get("fit_config")
    if type(n_train) is not int or n_train <= 0 or type(n_test) is not int or n_test <= 0:
        raise AuditError("manifest missing valid integer n_train / n_test")
    if not isinstance(fit_cfg, Mapping):
        raise AuditError("manifest missing fit_config mapping")
    is_full_t1 = (
        tuple(str(s["name"]) for s in registry) == _FULL_T1_CELL_NAMES
        and manifest.get("registry_sha256") == _FULL_T1_REGISTRY_SHA256
    )
    return (
        is_full_t1
        and n_train == _PROD_N_TRAIN
        and n_test == _PROD_N_TEST
        and dict(fit_cfg) == dict(_PROD_FIT_CONFIG)
    )


def _check_incomplete_marker(
    bundle_dir: Path,
    pub_status: str,
    pub_seeds: tuple[int, ...],
    *,
    is_official: bool,
    allow_incomplete: bool,
) -> None:
    is_fixture = pub_status.startswith("FIXTURE_INCOMPLETE ")
    if is_fixture and is_official:
        raise AuditError("FIXTURE_INCOMPLETE is only for non-production or reduced-registry fixtures")
    if not is_fixture and not is_official:
        raise AuditError(
            "official INCOMPLETE status requires canonical 29-cell T1 registry and production dimensions/config"
        )
    k = _parse_incomplete_count(pub_status, "FIXTURE_INCOMPLETE" if is_fixture else "INCOMPLETE")
    if len(pub_seeds) != k or not set(pub_seeds).issubset(set(_CONFIRM_SEEDS)):
        raise AuditError(
            f"{pub_status!r} published_seeds {pub_seeds} must be a {k}-seed subset of CONFIRM_SEEDS"
        )
    _require_exclusive_marker(bundle_dir, "INCOMPLETE")
    if not allow_incomplete:
        raise AuditError(f"refusing incomplete bundle ({pub_status}) without allow_incomplete=True")


def _check_manifest_markers(
    bundle_dir: Path, manifest: Mapping[str, object], *, allow_incomplete: bool
) -> None:
    pub_status = str(manifest.get("publication_status", ""))
    is_official = _manifest_is_official(manifest)
    raw_seeds = cast(Sequence[int], manifest.get("published_seeds", ()))
    pub_seeds = tuple(sorted(int(s) for s in raw_seeds))
    if len(pub_seeds) != len(set(pub_seeds)):
        raise AuditError("duplicate seed in manifest published_seeds")

    if pub_status in _COMPLETE_STATUS_RULES:
        want_official, want_seeds, marker = _COMPLETE_STATUS_RULES[pub_status]
        if is_official != want_official:
            raise AuditError(
                f"publication_status {pub_status!r} disagrees with canonical registry / production config"
            )
        if pub_seeds != want_seeds:
            raise AuditError(f"{pub_status} bundle must hold seeds {want_seeds}, got {pub_seeds}")
        _require_exclusive_marker(bundle_dir, marker)
        return
    if pub_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE ")):
        _check_incomplete_marker(
            bundle_dir, pub_status, pub_seeds, is_official=is_official, allow_incomplete=allow_incomplete
        )
        return
    raise AuditError(f"unrecognized publication_status {pub_status!r}")


def _check_manifest_digests_and_files(bundle_dir: Path, manifest: Mapping[str, object]) -> None:
    digest_pairs = (
        ("registry", "registry_sha256"),
        ("applicability", "applicability_sha256"),
        ("machine_class", "machine_class_id"),
    )
    for payload_key, digest_key in digest_pairs:
        if _canonical_sha256(manifest[payload_key]) != manifest.get(digest_key):
            raise AuditError(f"manifest {digest_key} does not match manifest {payload_key}")
    if manifest.get("thresholds") != _EXPECTED_THRESHOLDS:
        raise AuditError("manifest thresholds do not match pinned constants")

    recorded = cast(Mapping[str, str], manifest.get("file_sha256", {}))
    for fname in _BUNDLE_FILES:
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise AuditError(f"missing bundle file {fname}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != recorded.get(fname):
            raise AuditError(f"file_sha256 mismatch for {fname}")


def _check_manifest_and_markers(
    bundle_dir: Path, *, allow_incomplete: bool
) -> dict[str, object]:
    mpath = bundle_dir / "manifest.json"
    if not mpath.is_file():
        raise AuditError(f"missing manifest.json in {bundle_dir}")
    manifest = cast(dict[str, object], json.loads(mpath.read_text(encoding="utf-8")))
    _check_manifest_markers(bundle_dir, manifest, allow_incomplete=allow_incomplete)
    _check_manifest_digests_and_files(bundle_dir, manifest)
    return manifest


def _validate_fold_provenance(fr: Mapping[str, str], fid: tuple[str, str, int]) -> None:
    fb_count = int(fr["edge_is_fallback_count"])
    core_src = fr["core_source"]
    gen = fr["generator"]
    if gen == "screened":
        expected_src = "fallback" if fb_count > 0 else "discovery"
        if core_src != expected_src:
            raise AuditError(
                f"screened fold {fid} core_source={core_src!r} disagrees with "
                f"edge_is_fallback_count={fb_count}"
            )
    elif gen == "twohop" and (core_src != "planted" or fb_count != 0):
        raise AuditError(f"twohop fold {fid} has invalid core_source/fallback")
    elif gen in {"known1hop", "falseedge"} and (core_src != "single" or fb_count != 0):
        raise AuditError(f"{gen} fold {fid} has invalid core_source/fallback")


def _verify_manifest_folds(
    manifest: Mapping[str, object], folds_by_id: Mapping[tuple[str, str, int], dict[str, str]]
) -> None:
    manifest_folds = cast(Sequence[Mapping[str, object]], manifest["folds"])
    if len(manifest_folds) != len(folds_by_id):
        raise AuditError("folds.csv row count disagrees with manifest folds")
    for mf in manifest_folds:
        fid = (str(mf["generator"]), str(mf["regime"]), int(cast(int, mf["seed"])))
        if fid not in folds_by_id:
            raise AuditError(f"manifest fold missing from folds.csv: {fid}")
        fmeta = folds_by_id[fid]
        if fmeta["fold_sha256"] != mf["fold_sha256"] or fmeta["y_test_sha256"] != mf["y_test_sha256"]:
            raise AuditError(f"fold digests in folds.csv disagree with manifest for {fid}")


def _load_and_verify_folds(
    bundle_dir: Path, manifest: Mapping[str, object]
) -> dict[tuple[str, str, int], dict[str, str]]:
    with (bundle_dir / "folds.csv").open("r", encoding="utf-8", newline="") as fh:
        frows = list(csv.DictReader(fh))
    folds_by_id: dict[tuple[str, str, int], dict[str, str]] = {}
    for fr in frows:
        fid = (fr["generator"], fr["regime"], int(fr["seed"]))
        if fid in folds_by_id:
            raise AuditError(f"duplicate fold entry in folds.csv: {fid}")
        _validate_fold_provenance(fr, fid)
        folds_by_id[fid] = fr
    _verify_manifest_folds(manifest, folds_by_id)
    return folds_by_id


@dataclass(frozen=True)
class _RecomputedRow:
    key: RowKey
    status: str
    ratio: float | None
    share: float | None


_NEURAL_DIAG_COLS = frozenset({
    "diag_rgat_skip_ratio",
    "diag_edge_effect_ratio",
    "diag_null_attn_mass",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
})
_GATED_DIAG_COLS = frozenset({
    "diag_c_raw",
    "diag_c",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
})


_CAL_DIAG_COLS = frozenset({"diag_cal_alpha", "diag_cal_intercept"})


def _required_diag_cols(
    key: RowKey, spec_by_name: Mapping[str, Mapping[str, object]]
) -> frozenset[str]:
    reg_name, _gen, regime, _seed, cell, _cut = key
    if reg_name == "control":
        control_map = {
            "head_only": _NEURAL_DIAG_COLS,
            "MC1": _CAL_DIAG_COLS,
            "PC3": frozenset() if regime == "noise" else _CAL_DIAG_COLS,
        }
        return control_map.get(cell, frozenset())
    spec = spec_by_name[cell]
    if spec.get("base_cell") is None and spec.get("encoder") != "none":
        return _NEURAL_DIAG_COLS | {"diag_gamma"} if spec.get("readout") == "gated_linear" else _NEURAL_DIAG_COLS
    return _GATED_DIAG_COLS


def _check_diag_finiteness(
    row: Mapping[str, str],
    key: RowKey,
    spec_by_name: Mapping[str, Mapping[str, object]],
) -> None:
    if row["status"] != "ok":
        return
    required = _required_diag_cols(key, spec_by_name)
    for col in _DIAG_COLS:
        if col not in row:
            raise AuditError(f"missing diagnostic column {col} in rows.csv")
        raw = row[col]
        if raw == "":
            if col in required:
                raise AuditError(f"missing required diagnostic {col} on {key}")
            continue
        try:
            fval = float(raw)
        except ValueError as exc:
            raise AuditError(f"non-numeric {col}={raw!r} on {key}") from exc
        if not math.isfinite(fval):
            raise AuditError(f"non-finite {col}={raw!r} on {key}")


def _verify_row_array_presence(status: str, key: RowKey, arr_names: set[str]) -> None:
    want = _OK_ARRAYS if status == "ok" else _FAILED_ARRAYS
    for name in want:
        if _array_key(key, name) not in arr_names:
            raise AuditError(f"missing array {name} for {key}")
    if status != "ok":
        for forbidden in ("pred_raw", "pred_calibrated"):
            if _array_key(key, forbidden) in arr_names:
                raise AuditError(f"failed row must not carry {forbidden}: {key}")


def _verify_ok_row_metrics(
    row: Mapping[str, str],
    key: RowKey,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> _RecomputedRow:
    y_arr, ols_arr, ora_arr, raw_arr, cal_arr = arrays
    for arr in arrays:
        if arr.shape != y_arr.shape or not bool(np.isfinite(arr).all()):
            raise AuditError(f"invalid or non-finite prediction array on {key}")

    mse_raw = _mse(raw_arr, y_arr)
    mse_cal = _mse(cal_arr, y_arr)
    mse_ols = _mse(ols_arr, y_arr)
    mse_ora = _mse(ora_arr, y_arr)
    ratio = mse_raw / mse_ols
    ratio_cal = mse_cal / mse_ols
    share = None if row["regime"] == "noise" else _recoverable_share(mse_ols, mse_raw, mse_ora)
    share_cal = None if row["regime"] == "noise" else _recoverable_share(mse_ols, mse_cal, mse_ora)

    expected_cols = (
        ("mse_raw", mse_raw),
        ("mse_calibrated", mse_cal),
        ("mse_ols_start", mse_ols),
        ("mse_oracle", mse_ora),
        ("ratio", ratio),
        ("ratio_calibrated", ratio_cal),
        ("share", share),
        ("share_calibrated", share_cal),
    )
    for col, val in expected_cols:
        if row[col] != _fmt_float(val):
            raise AuditError(
                f"recomputed {col} mismatch on {key}: {row[col]!r} != {_fmt_float(val)!r}"
            )
    return _RecomputedRow(key, "ok", ratio, share)


@dataclass(frozen=True)
class _RowCheckContext:
    npz: Mapping[str, np.ndarray]
    arr_names: set[str]
    spec_by_name: Mapping[str, Mapping[str, object]]


def _verify_one_row_arrays(
    row: Mapping[str, str],
    key: RowKey,
    ctx: _RowCheckContext,
    fold_meta: Mapping[str, str],
) -> tuple[_RecomputedRow, np.ndarray, np.ndarray]:
    status = row["status"]
    if status not in _VALID_STATUSES:
        raise AuditError(f"invalid status {status!r} on {key}")
    if (
        row["fold_sha256"] != fold_meta["fold_sha256"]
        or row["y_test_sha256"] != fold_meta["y_test_sha256"]
    ):
        raise AuditError(f"fold/y_test digest mismatch between rows.csv and folds.csv for {key}")

    _verify_row_array_presence(status, key, ctx.arr_names)
    y_arr = np.ascontiguousarray(ctx.npz[_array_key(key, "y_test")], dtype=np.float64)
    ols_arr = ctx.npz[_array_key(key, "pred_ols_start")]
    ora_arr = ctx.npz[_array_key(key, "pred_oracle")]
    if hashlib.sha256(y_arr.tobytes()).hexdigest() != fold_meta["y_test_sha256"]:
        raise AuditError(f"saved y_test digest disagrees with pre-fit digest for {key}")

    if status != "ok":
        failed_empty_cols = (
            "mse_raw",
            "mse_calibrated",
            "mse_ols_start",
            "mse_oracle",
            "ratio",
            "ratio_calibrated",
            "share",
            "share_calibrated",
        )
        for col in failed_empty_cols:
            if row[col] != "":
                raise AuditError(f"failed row must leave {col} empty: {key}")
        return _RecomputedRow(key, status, None, None), ols_arr, ora_arr

    _check_diag_finiteness(row, key, ctx.spec_by_name)
    raw_arr = ctx.npz[_array_key(key, "pred_raw")]
    cal_arr = ctx.npz[_array_key(key, "pred_calibrated")]
    rec = _verify_ok_row_metrics(row, key, (y_arr, ols_arr, ora_arr, raw_arr, cal_arr))
    return rec, ols_arr, ora_arr


def _candidate_tier_empty(fold_meta: Mapping[str, str]) -> bool:
    if fold_meta["generator"] != "screened":
        return False
    fb_count = int(fold_meta["edge_is_fallback_count"])
    core_count = fb_count if fb_count > 0 else int(fold_meta["n_edges_q05"])
    return int(fold_meta["n_edges_total"]) - core_count == 0


def _bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    ac = np.ascontiguousarray(a)
    bc = np.ascontiguousarray(b)
    return ac.dtype == bc.dtype and ac.shape == bc.shape and ac.tobytes() == bc.tobytes()


def _verify_identity_pairs(
    recomputed: Mapping[RowKey, _RecomputedRow],
    npz: Mapping[str, np.ndarray],
    folds_by_id: Mapping[tuple[str, str, int], Mapping[str, str]],
) -> None:
    for (gen, reg, seed), fmeta in folds_by_id.items():
        pairs: list[tuple[RowKey, RowKey]] = []
        if gen == "twohop":
            pairs.append((
                ("graph", gen, reg, seed, "G20", "full"),
                ("architecture", gen, reg, seed, "A00", "full"),
            ))
        elif _candidate_tier_empty(fmeta):
            pairs.extend((
                (("graph", gen, reg, seed, "G10", "full"), ("graph", gen, reg, seed, "G00", "full")),
                (("graph", gen, reg, seed, "G11", "full"), ("graph", gen, reg, seed, "G01", "full")),
            ))
        for k_a, k_b in pairs:
            ra, rb = recomputed.get(k_a), recomputed.get(k_b)
            if ra is None or rb is None:
                continue
            if ra.status != rb.status:
                raise AuditError(
                    f"identity pair {k_a[4]} vs {k_b[4]} status mismatch on {(gen, reg, seed)}: "
                    f"{ra.status} vs {rb.status}"
                )
            if ra.status != "ok":
                continue
            for arr_name in ("pred_raw", "pred_calibrated"):
                if not _bytes_equal(npz[_array_key(k_a, arr_name)], npz[_array_key(k_b, arr_name)]):
                    raise AuditError(
                        f"identity pair {k_a[4]} vs {k_b[4]} diverged on {(gen, reg, seed)} ({arr_name})"
                    )


def _expected_keys(
    manifest: Mapping[str, object],
    folds_by_id: Mapping[tuple[str, str, int], dict[str, str]],
) -> set[RowKey]:
    registry = cast(Sequence[Mapping[str, object]], manifest["registry"])
    app_by_cell = {
        str(a["cell"]): a for a in cast(Sequence[Mapping[str, object]], manifest["applicability"])
    }
    pub_seeds = tuple(int(s) for s in cast(Sequence[int], manifest["published_seeds"]))
    required: set[RowKey] = set()
    has_a00 = False
    for spec in registry:
        name = str(spec["name"])
        reg_name = str(spec["registry"])
        if name == "A00":
            has_a00 = True
        for gen in cast(Sequence[str], spec["generators"]):
            for reg in _REGIMES:
                for s in pub_seeds:
                    required.add((reg_name, str(gen), reg, s, name, "full"))
        for cut_pair in cast(Sequence[Sequence[str]], app_by_cell[name]["required_cuts"]):
            for s in pub_seeds:
                required.add((reg_name, str(cut_pair[0]), "strong", s, name, str(cut_pair[1])))
    for gen, reg, s in folds_by_id:
        required.add(("control", gen, reg, s, "head_only", "full"))
        required.add(("control", gen, reg, s, "PC3", "full"))
        if has_a00 and gen in {"known1hop", "twohop", "falseedge"}:
            required.add(("control", gen, reg, s, "MC1", "full"))
    return required


def _record_or_check_fold_refs(
    fid: tuple[str, str, int],
    ols_arr: np.ndarray,
    ora_arr: np.ndarray,
    refs: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
) -> None:
    if fid not in refs:
        refs[fid] = (ols_arr.copy(), ora_arr.copy())
        return
    ref_ols, ref_ora = refs[fid]
    if not np.array_equal(ols_arr, ref_ols):
        raise AuditError(f"pred_ols_start differs across cells on fold {fid}")
    if not np.array_equal(ora_arr, ref_ora):
        raise AuditError(f"pred_oracle differs across cells on fold {fid}")


def _verify_rows_and_arrays(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    folds_by_id: Mapping[tuple[str, str, int], dict[str, str]],
) -> tuple[dict[RowKey, _RecomputedRow], int]:
    with (bundle_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))

    registry = cast(Sequence[Mapping[str, object]], manifest["registry"])
    spec_by_name = {str(s["name"]): s for s in registry}
    required = _expected_keys(manifest, folds_by_id)
    recomputed: dict[RowKey, _RecomputedRow] = {}
    fold_refs: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}

    with np.load(bundle_dir / "arrays.npz", allow_pickle=False) as npz:
        ctx = _RowCheckContext(npz, set(npz.files), spec_by_name)
        for row in raw_rows:
            key: RowKey = (
                row["registry"],
                row["generator"],
                row["regime"],
                int(row["seed"]),
                row["cell"],
                row["cut"],
            )
            if key in recomputed:
                raise AuditError(f"duplicate row key in rows.csv: {key}")
            fid = (row["generator"], row["regime"], int(row["seed"]))
            if fid not in folds_by_id:
                raise AuditError(f"row references unknown fold {fid}: {key}")
            rec, ols_arr, ora_arr = _verify_one_row_arrays(row, key, ctx, folds_by_id[fid])
            _record_or_check_fold_refs(fid, ols_arr, ora_arr, fold_refs)
            recomputed[key] = rec
        _verify_identity_pairs(recomputed, npz, folds_by_id)

    present = set(recomputed)
    missing = required - present
    extra = present - required
    if missing:
        raise AuditError(f"missing {len(missing)} required key(s), e.g. {sorted(missing)[0]}")
    if extra:
        raise AuditError(f"extra unexpected key(s) in rows.csv, e.g. {sorted(extra)[0]}")
    return recomputed, len(raw_rows)


def _combine_verdicts(verdicts: Sequence[str]) -> str:
    if not verdicts:
        return _V_NA
    if _V_FAILED_FIT in verdicts:
        return _V_FAILED_FIT
    if _V_FAIL in verdicts:
        return _V_FAIL
    if _V_NOT_EVAL in verdicts:
        return _V_NOT_EVAL
    return _V_PASS


def _eval_share_gate(
    cell_rows: Sequence[_RecomputedRow], ref_rows: Sequence[_RecomputedRow], *, is_lift: bool
) -> str:
    if any(r.status != "ok" for r in cell_rows) or any(r.status != "ok" for r in ref_rows):
        return _V_FAILED_FIT
    deltas = [
        float(c.share) - float(r.share)
        for c, r in zip(cell_rows, ref_rows, strict=True)
        if c.share is not None and r.share is not None
    ]
    if len(deltas) < SEEDS_POSITIVE_MIN:
        return _V_NOT_EVAL
    mean_d = _exact_mean(deltas)
    if is_lift:
        n_pos = sum(1 for d in deltas if d > 0.0)
        return _V_PASS if (mean_d >= LIFT_MIN and n_pos >= SEEDS_POSITIVE_MIN) else _V_FAIL
    return _V_PASS if mean_d >= NO_HARM else _V_FAIL


def _eval_noise_gate(
    cell_rows: Sequence[_RecomputedRow], ctrl_rows: Sequence[_RecomputedRow]
) -> tuple[str, str, str]:
    if any(r.status != "ok" for r in cell_rows):
        return _V_FAILED_FIT, _V_FAILED_FIT, _V_FAILED_FIT
    c_rat = [float(cast(float, r.ratio)) for r in cell_rows]
    mean_rat = _exact_mean(c_rat)
    n1 = _V_PASS if mean_rat <= NOISE_MAX else _V_FAIL
    if any(r.status != "ok" for r in ctrl_rows):
        return n1, _V_FAILED_FIT, _V_FAILED_FIT
    k_rat = [float(cast(float, r.ratio)) for r in ctrl_rows]
    mean_diff = _exact_mean([c - k for c, k in zip(c_rat, k_rat, strict=True)])
    n2 = _V_PASS if mean_diff <= NOISE_PAIRED_TOL else _V_FAIL
    xn = _V_PASS if (mean_rat <= X_NOISE_MAX and n2 == _V_PASS) else _V_FAIL
    return n1, n2, xn


def _eval_bypass_gate(cut_rows: Sequence[_RecomputedRow]) -> str:
    if any(r.status != "ok" for r in cut_rows):
        return _V_FAILED_FIT
    valid = [float(r.share) for r in cut_rows if r.share is not None]
    if len(valid) < SEEDS_POSITIVE_MIN:
        return _V_NOT_EVAL
    return _V_PASS if _exact_mean(valid) <= CUT_MAX else _V_FAIL


def _recompute_one_cell_verdicts(
    recomputed: Mapping[RowKey, _RecomputedRow],
    spec: Mapping[str, object],
    spec_by_name: Mapping[str, Mapping[str, object]],
    app: Mapping[str, object],
    mode_and_seeds: tuple[str, tuple[int, ...]],
) -> tuple[dict[str, object], dict[str, object]]:
    pub_status, seeds = mode_and_seeds
    name = str(spec["name"])
    reg_name = str(spec["registry"])
    status = str(spec["status"])
    noise_gens = tuple(str(g) for g in cast(Sequence[str], app["noise_generators"]))
    sig_gens = tuple(str(g) for g in cast(Sequence[str], app["signal_generators"]))
    path_cut = cast(Sequence[str] | None, app["path_cut"])
    bypass_cuts = tuple((str(p[0]), str(p[1])) for p in cast(Sequence[Sequence[str]], app["bypass_cuts"]))

    if status == "control":
        leg_g = dict.fromkeys(("N1", "N2", "L-strong", "H-moderate", "Path", "Bypass"), _V_NA)
        exp_g = dict.fromkeys(("X-M", "X-S", "X-N"), _V_NA)
        return (
            {"cell": name, "registry": reg_name, "status": status, "track": "legacy", "gates": leg_g, "passed": False, "criterion_changed_post_result": False, "confirmatory": True},
            {"cell": name, "registry": reg_name, "status": status, "track": "exploratory", "gates": exp_g, "passed": False, "criterion_changed_post_result": True, "confirmatory": False},
        )

    if pub_status in {"DEV_COMPLETE", "FIXTURE_DEV_COMPLETE"} or pub_status.startswith(
        ("INCOMPLETE ", "FIXTURE_INCOMPLETE ")
    ):
        uv = _V_UNEVAL_DEV if pub_status in {"DEV_COMPLETE", "FIXTURE_DEV_COMPLETE"} else _V_UNEVAL_INC
        leg_g = {
            "N1": uv if noise_gens else _V_NA,
            "N2": uv if noise_gens else _V_NA,
            "L-strong": uv if sig_gens else _V_NA,
            "H-moderate": uv if sig_gens else _V_NA,
            "Path": uv if path_cut is not None else _V_NA,
            "Bypass": uv if bypass_cuts else _V_NA,
        }
        exp_g = {
            "X-M": uv if sig_gens else _V_NA,
            "X-S": uv if sig_gens else _V_NA,
            "X-N": uv if noise_gens else _V_NA,
        }
        return (
            {"cell": name, "registry": reg_name, "status": status, "track": "legacy", "gates": leg_g, "passed": False, "criterion_changed_post_result": False, "confirmatory": True},
            {"cell": name, "registry": reg_name, "status": status, "track": "exploratory", "gates": exp_g, "passed": False, "criterion_changed_post_result": True, "confirmatory": False},
        )

    def _series(cell_n: str, gen: str, reg: str, cut: str = "full") -> list[_RecomputedRow]:
        r_name = str(spec_by_name[cell_n]["registry"])
        return [recomputed[(r_name, gen, reg, s, cell_n, cut)] for s in seeds]

    triples = [
        _eval_noise_gate(_series(name, g, "noise"), _series(cast(str, _control_for_spec(spec, g)), g, "noise"))
        for g in noise_gens
    ]
    n1 = _combine_verdicts([t[0] for t in triples])
    n2 = _combine_verdicts([t[1] for t in triples])
    xn = _combine_verdicts([t[2] for t in triples])
    l_s = _combine_verdicts([
        _eval_share_gate(_series(name, g, "strong"), _series(cast(str, _control_for_spec(spec, g)), g, "strong"), is_lift=True)
        for g in sig_gens
    ])
    h_m = _combine_verdicts([
        _eval_share_gate(_series(name, g, "moderate"), _series(cast(str, _control_for_spec(spec, g)), g, "moderate"), is_lift=False)
        for g in sig_gens
    ])
    xm = _combine_verdicts([
        _eval_share_gate(_series(name, g, "moderate"), _series(cast(str, _control_for_spec(spec, g)), g, "moderate"), is_lift=True)
        for g in sig_gens
    ])
    xs = _combine_verdicts([
        _eval_share_gate(_series(name, g, "strong"), _series(cast(str, _control_for_spec(spec, g)), g, "strong"), is_lift=False)
        for g in sig_gens
    ])
    path_v = (
        _V_NA
        if path_cut is None
        else _eval_share_gate(
            _series(name, str(path_cut[0]), "strong", "full"),
            _series(name, str(path_cut[0]), "strong", str(path_cut[1])),
            is_lift=True,
        )
    )
    bypass_v = _combine_verdicts([
        _eval_bypass_gate(_series(name, bg, "strong", bc)) for bg, bc in bypass_cuts
    ])
    leg_g = {"N1": n1, "N2": n2, "L-strong": l_s, "H-moderate": h_m, "Path": path_v, "Bypass": bypass_v}
    exp_g = {"X-M": xm, "X-S": xs, "X-N": xn}
    app_leg = [v for v in leg_g.values() if v != _V_NA]
    leg_pass = status == "candidate" and bool(app_leg) and all(v == _V_PASS for v in app_leg)
    exp_pass = all(v == _V_PASS for v in exp_g.values())
    return (
        {"cell": name, "registry": reg_name, "status": status, "track": "legacy", "gates": leg_g, "passed": leg_pass, "criterion_changed_post_result": False, "confirmatory": True},
        {"cell": name, "registry": reg_name, "status": status, "track": "exploratory", "gates": exp_g, "passed": exp_pass, "criterion_changed_post_result": True, "confirmatory": False},
    )


def _factor_contrast_specs(
    registry: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, str, str, str, str, tuple[tuple[str, str, str, str], ...]], ...]:
    base: list[tuple[str, str, str, str, str, tuple[tuple[str, str, str, str], ...]]] = [
        ("H-A1", "Encoder effect", "known1hop", "strong", "lift", (("A10", "full", "A00", "full"), ("A11", "full", "A01", "full"))),
        ("H-A2", "Readout effect", "known1hop", "strong", "lift", (("A01", "full", "A00", "full"), ("A11", "full", "A10", "full"))),
        ("H-B1", "Tier effect at fixed attention", "screened", "moderate", "lift", (("G11", "full", "G01", "full"), ("G10", "full", "G00", "full"))),
        ("H-B1s", "Tiers do no harm", "screened", "strong", "no_harm", (("G11", "full", "G01", "full"), ("G10", "full", "G00", "full"))),
        ("H-B2", "More edges versus tier labels", "screened", "moderate", "lift", (("G20", "full", "G00", "full"), ("G10", "full", "G20", "full"))),
        ("H-B3", "Candidate hop restores a path", "twohop", "strong", "lift", (("G11", "full", "G01", "full"), ("G10", "full", "G00", "full"), ("G11", "full", "G11", "NC2"), ("G10", "full", "G10", "NC2"))),
        ("H-B4", "Normalisation and abstention", "screened", "moderate", "lift", (("G1X", "full", "G10", "full"), ("G11", "full", "G1X", "full"), ("G01", "full", "G00", "full"))),
        ("H-B4", "Normalisation and abstention", "twohop", "moderate", "lift", (("G1X", "full", "G10", "full"), ("G11", "full", "G1X", "full"), ("G01", "full", "G00", "full"))),
        ("H-B5", "Two tiers versus single q<=.10", "screened", "moderate", "lift", (("G10", "full", "Gq10", "full"), ("G11", "full", "Gq10", "full"), ("Gq10", "full", "G00", "full"))),
        ("H-B5", "Two tiers versus single q<=.10", "screened", "strong", "no_harm", (("G10", "full", "Gq10", "full"), ("G11", "full", "Gq10", "full"), ("Gq10", "full", "G00", "full"))),
        ("H-B5", "Two tiers versus single q<=.10", "screened", "noise", "noise_paired", (("G10", "full", "Gq10", "full"), ("G11", "full", "Gq10", "full"), ("Gq10", "full", "G00", "full"))),
        ("H-P1", "Package 2-edge versus 1-edge light", "screened", "moderate", "lift", (("P11", "full", "PL0", "full"),)),
        ("H-P1", "Package 2-edge versus 1-edge light", "twohop", "strong", "lift", (("P11", "full", "PL0", "full"),)),
    ]
    for spec in registry:
        if spec["status"] != "secondary":
            continue
        cname = str(spec["name"])
        for gen in cast(Sequence[str], spec["generators"]):
            for reg, mode in (("moderate", "lift"), ("strong", "no_harm"), ("noise", "noise_paired")):
                base.append(
                    (f"H-P2:{cname}", f"Secondary option {cname} vs P11", str(gen), reg, mode, ((cname, "full", "P11", "full"),))
                )
    return tuple(base)


def _eval_contrast_row(
    recomputed: Mapping[RowKey, _RecomputedRow],
    spec_by_name: Mapping[str, Mapping[str, object]],
    seeds: tuple[int, ...],
    pub_status: str,
    contrast: tuple[str, str, str, str, str, tuple[tuple[str, str, str, str], ...]],
) -> dict[str, str]:
    cid, claim, gen, reg, mode, pairs = contrast
    pair_desc = "; ".join(
        f"{a}{'' if ca == 'full' else f'[{ca}]'}-{b}{'' if cb == 'full' else f'[{cb}]'}"
        for a, ca, b, cb in pairs
    )
    needed = {c for a, _, b, _ in pairs for c in (a, b)}
    if not needed.issubset(spec_by_name):
        verdict = _V_NA
    elif pub_status in {"DEV_COMPLETE", "FIXTURE_DEV_COMPLETE"}:
        verdict = _V_UNEVAL_DEV
    elif pub_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE ")):
        verdict = _V_UNEVAL_INC
    else:
        subs: list[str] = []
        for a, ca, b, cb in pairs:
            ka = [(str(spec_by_name[a]["registry"]), gen, reg, s, a, ca) for s in seeds]
            kb = [(str(spec_by_name[b]["registry"]), gen, reg, s, b, cb) for s in seeds]
            if not all(k in recomputed for k in (*ka, *kb)):
                subs.append(_V_NA)
                continue
            ra, rb = [recomputed[k] for k in ka], [recomputed[k] for k in kb]
            if mode == "noise_paired":
                _, n2, _ = _eval_noise_gate(ra, rb)
                subs.append(n2)
            else:
                subs.append(_eval_share_gate(ra, rb, is_lift=(mode == "lift")))
        verdict = _combine_verdicts(subs)
    return {
        "contrast_id": cid,
        "claim": claim,
        "generator": gen,
        "regime": reg,
        "mode": mode,
        "pairs": pair_desc,
        "verdict": verdict,
    }


def _summary_t1_row(
    recomputed: Mapping[RowKey, _RecomputedRow],
    spec_by_name: Mapping[str, Mapping[str, object]],
    verdicts: Mapping[str, Mapping[str, object]],
    seeds: tuple[int, ...],
    panel: tuple[Mapping[str, object], str, str],
) -> dict[str, str]:
    spec, gen, reg = panel
    name = str(spec["name"])
    reg_name = str(spec["registry"])
    status = str(spec["status"])
    leg = verdicts[f"{name}:legacy"]
    exp = verdicts[f"{name}:exploratory"]
    leg_g = cast(Mapping[str, str], leg["gates"])
    exp_g = cast(Mapping[str, str], exp["gates"])
    gate_cols = {
        "gate_N1": leg_g["N1"],
        "gate_N2": leg_g["N2"],
        "gate_L_strong": leg_g["L-strong"],
        "gate_H_moderate": leg_g["H-moderate"],
        "gate_Path": leg_g["Path"],
        "gate_Bypass": leg_g["Bypass"],
        "legacy_candidate": _fmt_bool(bool(leg["passed"])),
        "gate_X_M": exp_g["X-M"],
        "gate_X_S": exp_g["X-S"],
        "gate_X_N": exp_g["X-N"],
        "exploratory_supported": _fmt_bool(bool(exp["passed"])),
        "criterion_changed_post_result": _fmt_bool(bool(exp["criterion_changed_post_result"])),
        "confirmatory": _fmt_bool(bool(exp["confirmatory"])),
    }
    if gen not in cast(Sequence[str], spec["generators"]):
        return {
            "cell": name,
            "registry": reg_name,
            "status": status,
            "control": "",
            "generator": gen,
            "regime": reg,
            "applicability": _V_NA,
            "seeds_total": "0",
            "seeds_ok": "0",
            "seeds_failed": "0",
            "mean_ratio": "",
            "mean_share": "",
            "share_valid_seeds": "0",
            "mean_delta_ratio": "",
            "mean_delta_share": "",
            "delta_share_seeds_pos": "",
            **gate_cols,
        }

    ctrl_name = _control_for_spec(spec, gen) or ""
    c_rows = [recomputed[(reg_name, gen, reg, s, name, "full")] for s in seeds]
    ok_rows = [r for r in c_rows if r.status == "ok"]
    mean_rat = _exact_mean([float(cast(float, r.ratio)) for r in ok_rows]) if ok_rows else None
    valid_sh = [float(r.share) for r in ok_rows if r.share is not None]
    mean_sh = _exact_mean(valid_sh) if valid_sh else None

    mean_dr: float | None = None
    mean_ds: float | None = None
    n_pos_ds: int | None = None
    if ctrl_name:
        ctrl_reg = str(spec_by_name[ctrl_name]["registry"])
        k_rows = [recomputed[(ctrl_reg, gen, reg, s, ctrl_name, "full")] for s in seeds]
        r_diffs = [
            float(cast(float, c.ratio)) - float(cast(float, k.ratio))
            for c, k in zip(c_rows, k_rows, strict=True)
            if c.status == "ok" and k.status == "ok"
        ]
        if r_diffs:
            mean_dr = _exact_mean(r_diffs)
        s_diffs = [
            float(c.share) - float(k.share)
            for c, k in zip(c_rows, k_rows, strict=True)
            if c.status == "ok" and k.status == "ok" and c.share is not None and k.share is not None
        ]
        if s_diffs:
            mean_ds = _exact_mean(s_diffs)
            n_pos_ds = sum(1 for d in s_diffs if d > 0.0)

    return {
        "cell": name,
        "registry": reg_name,
        "status": status,
        "control": ctrl_name,
        "generator": gen,
        "regime": reg,
        "applicability": "applicable",
        "seeds_total": str(len(c_rows)),
        "seeds_ok": str(len(ok_rows)),
        "seeds_failed": str(len(c_rows) - len(ok_rows)),
        "mean_ratio": _fmt_float(mean_rat),
        "mean_share": _fmt_float(mean_sh),
        "share_valid_seeds": str(len(valid_sh)),
        "mean_delta_ratio": _fmt_float(mean_dr),
        "mean_delta_share": _fmt_float(mean_ds),
        "delta_share_seeds_pos": _fmt_opt_int(n_pos_ds),
        **gate_cols,
    }


def _md_table(cols: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines.extend("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows)
    return "\n".join(lines) + "\n"


def _regenerate_a1_summaries(
    recomputed: Mapping[RowKey, _RecomputedRow],
    manifest: Mapping[str, object],
    verdicts: Mapping[str, Mapping[str, object]],
) -> tuple[bytes, bytes]:
    registry = cast(Sequence[Mapping[str, object]], manifest["registry"])
    spec_by_name = {str(s["name"]): s for s in registry}
    pub_status = str(manifest["publication_status"])
    seeds = tuple(sorted(int(s) for s in cast(Sequence[int], manifest["published_seeds"])))

    n_total = len(registry)
    n_cand = sum(1 for s in registry if s["status"] == "candidate")
    n_ref = sum(1 for s in registry if s["status"] == "reference")
    n_sec = sum(1 for s in registry if s["status"] == "secondary")
    n_compared = n_cand + n_ref + n_sec

    t1 = [
        _summary_t1_row(recomputed, spec_by_name, verdicts, seeds, (spec, gen, reg))
        for spec in registry
        for gen in _GENERATORS_ORDER
        for reg in _REGIMES
    ]
    t2 = [
        _eval_contrast_row(recomputed, spec_by_name, seeds, pub_status, c)
        for c in _factor_contrast_specs(registry)
    ]

    buf = io.StringIO()
    buf.write(
        f"# status={pub_status}; cells_tested={n_compared}; "
        f"candidates={n_cand}; reference={n_ref}; "
        f"secondary={n_sec}; registry_ids={n_total}\n"
    )
    w1 = csv.DictWriter(buf, fieldnames=_SUMMARY_TABLE1_COLS, lineterminator="\n")
    w1.writeheader()
    w1.writerows(t1)
    buf.write("\n# factor_contrasts\n")
    w2 = csv.DictWriter(buf, fieldnames=_SUMMARY_TABLE2_COLS, lineterminator="\n")
    w2.writeheader()
    w2.writerows(t2)

    md_text = "".join([
        f"# Light-Graph Results Summary ({pub_status})\n\n",
        (
            f"Cells tested: {n_compared} ({n_cand} candidates, {n_ref} reference, "
            f"{n_sec} secondary; {n_total} registry IDs)\n\n"
        ),
        "## Matrix Summary\n\n",
        _md_table(_SUMMARY_TABLE1_COLS, t1),
        "\n## Factor Contrasts\n\n",
        _md_table(_SUMMARY_TABLE2_COLS, t2),
    ])
    return buf.getvalue().encode("utf-8"), md_text.encode("utf-8")


def audit_bundle(bundle_dir: Path, *, allow_incomplete: bool = False) -> AuditReport:
    """Independently verify a published bundle and regenerate all metrics, verdicts and A1 summaries."""
    root = Path(bundle_dir)
    manifest = _check_manifest_and_markers(root, allow_incomplete=allow_incomplete)
    folds_by_id = _load_and_verify_folds(root, manifest)
    recomputed, n_rows = _verify_rows_and_arrays(root, manifest, folds_by_id)

    registry = cast(Sequence[Mapping[str, object]], manifest["registry"])
    spec_by_name = {str(s["name"]): s for s in registry}
    app_by_cell = {
        str(a["cell"]): a for a in cast(Sequence[Mapping[str, object]], manifest["applicability"])
    }
    pub_status = str(manifest["publication_status"])
    seeds = tuple(sorted(int(s) for s in cast(Sequence[int], manifest["published_seeds"])))

    verdicts: dict[str, dict[str, object]] = {}
    for spec in registry:
        cname = str(spec["name"])
        leg, exp = _recompute_one_cell_verdicts(
            recomputed, spec, spec_by_name, app_by_cell[cname], (pub_status, seeds)
        )
        verdicts[f"{cname}:legacy"] = leg
        verdicts[f"{cname}:exploratory"] = exp

    if verdicts != manifest.get("verdicts"):
        raise AuditError("recomputed gate verdicts disagree with manifest.json")

    regen_csv, regen_md = _regenerate_a1_summaries(recomputed, manifest, verdicts)
    if (root / "summary.csv").read_bytes() != regen_csv:
        raise AuditError("regenerated summary.csv differs from published summary.csv")
    if (root / "summary.md").read_bytes() != regen_md:
        raise AuditError("regenerated summary.md differs from published summary.md")

    return AuditReport(
        bundle_dir=root,
        publication_status=pub_status,
        n_rows=n_rows,
        n_folds=len(folds_by_id),
        verdicts=verdicts,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -B scripts/diagnostics/lg_audit.py DIR [--allow-incomplete]``."""
    parser = argparse.ArgumentParser(description="Independent light-graph bundle auditor")
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    try:
        audit_bundle(args.bundle_dir, allow_incomplete=args.allow_incomplete)
    except AuditError as exc:
        sys.stderr.write(f"AUDIT FAILED: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
