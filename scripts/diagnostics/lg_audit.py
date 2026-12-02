"""Independent numpy-only auditor for published light-graph bundles (plan T9, A1, A3).

Imports only the Python standard library and NumPy — never ``lg_experiment`` or PyTorch.
Recomputes every forecast-derived metric, gate verdict, and A1 summary strictly from
``arrays.npz``, ``folds.csv``, ``rows.csv``, and ``manifest.json``.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import asdict, dataclass
import functools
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
    "audit_package_bundle",
    "audit_package_coverage",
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
_FULL_T1_APPLICABILITY_SHA256 = "a8093a129ed71d4c9f7a54b552b7aba870ed137b3e03167b7b24c8bbf5815c9c"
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


def _verify_bundle_fit_pin(manifest: Mapping[str, object]) -> None:
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    import lg_fitpin as lgfp

    try:
        lgfp.verify_manifest_fit_pin_record(manifest)
    except lgfp.FitPinError as exc:
        raise AuditError(str(exc)) from exc


def _check_manifest_and_markers(
    bundle_dir: Path, *, allow_incomplete: bool
) -> dict[str, object]:
    mpath = bundle_dir / "manifest.json"
    if not mpath.is_file():
        raise AuditError(f"missing manifest.json in {bundle_dir}")
    manifest = cast(dict[str, object], json.loads(mpath.read_text(encoding="utf-8")))
    _check_manifest_markers(bundle_dir, manifest, allow_incomplete=allow_incomplete)
    _check_manifest_digests_and_files(bundle_dir, manifest)
    _verify_bundle_fit_pin(manifest)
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


def _parse_prior_bundles(items: Sequence[str]) -> dict[str, Path] | None:
    if not items:
        return None
    priors: dict[str, Path] = {}
    for raw in items:
        if "=" not in raw:
            raise AuditError(f"--prior-bundle must be TIER=PATH, got {raw!r}")
        tier_name, path_str = raw.split("=", 1)
        if not tier_name.strip() or not path_str.strip():
            raise AuditError(f"--prior-bundle must be TIER=PATH, got {raw!r}")
        priors[tier_name.strip()] = Path(path_str.strip())
    return priors


def _is_package_bundle_dir(bundle_dir: Path) -> bool:
    mpath = Path(bundle_dir) / "manifest.json"
    if not mpath.is_file():
        return False
    try:
        man = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(man, Mapping) and man.get("schema_version") == _PACKAGE_SCHEMA_VERSION


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -B scripts/diagnostics/lg_audit.py DIR [options]``."""
    parser = argparse.ArgumentParser(description="Independent light-graph bundle auditor")
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--t1-a3-manifest", type=Path, default=None)
    parser.add_argument("--prior-bundle", action="append", default=[])
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--fit-revision-manifest", type=Path, default=None)
    parser.add_argument("--refit-check-receipt", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.package or _is_package_bundle_dir(args.bundle_dir):
            audit_package_bundle(
                args.bundle_dir,
                t1_a3_manifest_path=args.t1_a3_manifest,
                prior_bundle_dirs=_parse_prior_bundles(args.prior_bundle),
                work_root=args.work_root,
                allow_incomplete=args.allow_incomplete,
                fit_revision_manifest=args.fit_revision_manifest,
                refit_check_receipt=args.refit_check_receipt,
            )
        else:
            audit_bundle(args.bundle_dir, allow_incomplete=args.allow_incomplete)
    except AuditError as exc:
        sys.stderr.write(f"AUDIT FAILED: {exc}\n")
        return 1
    return 0


# ---------------------------------------------------------------------------
# A4 4c: Standalone numpy-only auditor for exploratory package bundles
# ---------------------------------------------------------------------------

_PACKAGE_TIERS = frozenset({"PkgH", "PkgH-B", "PkgJ"})
_PACKAGE_FILES: tuple[str, ...] = ("rows.csv", "folds.csv", "arrays.npz", "verdicts.json")
_PACKAGE_SCHEMA_VERSION = "lg-package-bundle-v1"
_T1_A3_SCHEMA_VERSION = "lg-t1-a3-manifest-v1"
_A3_FACTOR_ORDER: tuple[str, ...] = (
    "E", "R", "S", "G", "N", "AB", "SC", "D", "H", "B", "EA", "EW", "AN", "NE", "I", "TC", "W", "RN",
)


def _pkg_array_key(row: Mapping[str, str], arr_name: str) -> str:
    return (
        f"{row['role']}__{row['generator']}__{row['regime']}__seed{row['seed']}"
        f"__b{row['sample_size']}__d{row['draw']}__{row['key_digest']}__{arr_name}"
    )


def _parse_pkg_incomplete_count(pub_status: str, prefix: str, expected_total: int) -> int:
    rest = pub_status.removeprefix(f"{prefix} ")
    parts = rest.split("/")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise AuditError(f"malformed incomplete publication_status {pub_status!r}")
    k, total = int(parts[0]), int(parts[1])
    if total != expected_total or not (2 <= k < total):
        raise AuditError(f"invalid incomplete seed count in {pub_status!r}")
    return k


def _check_pkg_manifest_markers(
    bundle_dir: Path, manifest: Mapping[str, object], *, allow_incomplete: bool
) -> None:
    pub_status = str(manifest.get("publication_status", ""))
    raw_seeds = cast(Sequence[int], manifest.get("published_seeds", ()))
    pub_seeds = tuple(sorted(int(s) for s in raw_seeds))
    raw_exp = cast(Sequence[int] | None, manifest.get("expected_seeds"))
    exp_seeds = tuple(sorted(int(s) for s in raw_exp)) if raw_exp is not None else _CONFIRM_SEEDS
    if len(pub_seeds) != len(set(pub_seeds)):
        raise AuditError("duplicate seed in package manifest published_seeds")
    if pub_status in _COMPLETE_STATUS_RULES:
        _, want_seeds, marker = _COMPLETE_STATUS_RULES[pub_status]
        if pub_status == "FIXTURE_COMPLETE":
            if (
                len(pub_seeds) < 2
                or pub_seeds != exp_seeds
                or not set(pub_seeds).issubset(set(_CONFIRM_SEEDS))
            ):
                raise AuditError(f"{pub_status} package invalid published_seeds {pub_seeds}")
        elif pub_seeds != want_seeds:
            raise AuditError(f"{pub_status} package must hold seeds {want_seeds}, got {pub_seeds}")
        _require_exclusive_marker(bundle_dir, marker)
        return
    if pub_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE ")):
        prefix = "FIXTURE_INCOMPLETE" if pub_status.startswith("FIXTURE_") else "INCOMPLETE"
        expected_total = len(exp_seeds) if prefix == "FIXTURE_INCOMPLETE" else len(_CONFIRM_SEEDS)
        k = _parse_pkg_incomplete_count(pub_status, prefix, expected_total)
        if len(pub_seeds) != k or not set(pub_seeds).issubset(set(exp_seeds)) or not set(exp_seeds).issubset(set(_CONFIRM_SEEDS)):
            raise AuditError(f"{pub_status!r} published_seeds invalid: {pub_seeds}")
        _require_exclusive_marker(bundle_dir, "INCOMPLETE")
        if not allow_incomplete:
            raise AuditError(f"refusing incomplete package ({pub_status}) without allow_incomplete=True")
        return
    raise AuditError(f"unrecognized package publication_status {pub_status!r}")


def _pkg_required_file_names(bundle_dir: Path, manifest: Mapping[str, object]) -> list[str]:
    recorded = cast(Mapping[str, str], manifest.get("file_sha256", {}))
    names = list(_PACKAGE_FILES)
    if "effects.json" in recorded or (bundle_dir / "effects.json").is_file():
        names.append("effects.json")
    if "readings_summary" in manifest or "readings.json" in recorded:
        names.append("readings.json")
    return names


def _check_pkg_files_and_priors(
    bundle_dir: Path, manifest: Mapping[str, object], tier: str
) -> None:
    recorded = cast(Mapping[str, str], manifest.get("file_sha256", {}))
    for fname in _pkg_required_file_names(bundle_dir, manifest):
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise AuditError(f"missing package bundle file {fname}")
        if hashlib.sha256(fpath.read_bytes()).hexdigest() != recorded.get(fname):
            raise AuditError(f"file_sha256 mismatch for {fname}")
    if "readings_summary" in manifest:
        saved_r = json.loads((bundle_dir / "readings.json").read_text(encoding="utf-8"))
        if saved_r != manifest["readings_summary"]:
            raise AuditError("readings.json disagrees with manifest readings_summary")
    priors = cast(Mapping[str, Mapping[str, str]], manifest.get("prior_bundle_manifests", {}))
    if tier == "PkgJ" and "PkgH" not in priors:
        raise AuditError("PkgJ manifest must cite PkgH in prior_bundle_manifests")
    mc_id = str(manifest["machine_class_id"])
    for ptier, pinfo in priors.items():
        if pinfo.get("machine_class_id") != mc_id:
            raise AuditError(f"prior bundle {ptier} machine_class_id disagrees with {tier}")


@functools.lru_cache(maxsize=1)
def _frozen_a4_effects() -> tuple[object, ...]:
    _import_lg_readings()
    import lg_readings as lgread

    return tuple(lgread.build_a4_effect_list())


@functools.lru_cache(maxsize=1)
def _expected_a4_registry_sha256() -> str:
    _import_lg_readings()
    import lg_readings as lgread
    import lg_registry as lgr

    return lgr.registry_sha256(
        t1_registry_sha=_FULL_T1_REGISTRY_SHA256,
        t1_applicability_sha=_FULL_T1_APPLICABILITY_SHA256,
        effects_sha=lgread.effects_sha256(cast(Sequence[lgread.EffectSpec], _frozen_a4_effects())),
    )


def _check_pkg_manifest_and_files(
    bundle_dir: Path, *, allow_incomplete: bool
) -> dict[str, object]:
    mpath = bundle_dir / "manifest.json"
    if not mpath.is_file():
        raise AuditError(f"missing manifest.json in {bundle_dir}")
    manifest = cast(dict[str, object], json.loads(mpath.read_text(encoding="utf-8")))
    if manifest.get("schema_version") != _PACKAGE_SCHEMA_VERSION:
        raise AuditError(f"unexpected package schema_version {manifest.get('schema_version')!r}")
    tier = str(manifest.get("tier", ""))
    if tier not in _PACKAGE_TIERS:
        raise AuditError(f"unexpected package tier {tier!r}")
    _check_pkg_manifest_markers(bundle_dir, manifest, allow_incomplete=allow_incomplete)
    if _canonical_sha256(manifest["machine_class"]) != manifest.get("machine_class_id"):
        raise AuditError("package manifest machine_class_id does not match machine_class")
    expected_reg_sha = _expected_a4_registry_sha256()
    if manifest.get("registry_sha256") != expected_reg_sha:
        raise AuditError(
            f"package manifest registry_sha256 {manifest.get('registry_sha256')!r} "
            f"disagrees with frozen A4 registry {expected_reg_sha!r}"
        )
    if manifest.get("thresholds") != _EXPECTED_THRESHOLDS:
        raise AuditError("package manifest thresholds do not match pinned constants")
    if not str(manifest.get("t1_a3_manifest_sha256", "")).strip():
        raise AuditError("package manifest missing t1_a3_manifest_sha256")
    _check_pkg_files_and_priors(bundle_dir, manifest, tier)
    _verify_bundle_fit_pin(manifest)
    return manifest


def _verify_t1_reading_records(t1_a3: Mapping[str, object], work_root: Path) -> None:
    for digest, exp_sha in cast(
        Mapping[str, str], t1_a3.get("reading_record_sha256", {})
    ).items():
        r_path = work_root / "checkpoints" / digest[:2] / digest / "readings.json"
        if not r_path.is_file():
            raise AuditError(f"missing T1 reading record for {digest}")
        if hashlib.sha256(r_path.read_bytes()).hexdigest() != exp_sha:
            raise AuditError(f"T1 reading record digest mismatch for {digest}")


def _verify_pkg_t1_a3_citation(
    manifest: Mapping[str, object], t1_a3_manifest_path: Path, work_root: Path | None
) -> None:
    mc_id = str(manifest["machine_class_id"])
    mp = Path(t1_a3_manifest_path)
    if not mp.is_file():
        raise AuditError(f"missing t1_a3_manifest.json: {mp}")
    mbytes = mp.read_bytes()
    if hashlib.sha256(mbytes).hexdigest() != manifest.get("t1_a3_manifest_sha256"):
        raise AuditError("t1_a3_manifest.json digest disagrees with package manifest")
    t1_a3 = cast(dict[str, object], json.loads(mbytes.decode("utf-8")))
    if t1_a3.get("schema_version") != _T1_A3_SCHEMA_VERSION:
        raise AuditError("unexpected t1_a3_manifest schema_version")
    if t1_a3.get("machine_class_id") != mc_id:
        raise AuditError("t1_a3_manifest machine_class_id disagrees with package manifest")
    map_path = mp.parent / "t1_tuple_map.csv"
    if not map_path.is_file():
        raise AuditError(f"missing t1_tuple_map.csv alongside {mp}")
    if hashlib.sha256(map_path.read_bytes()).hexdigest() != t1_a3.get("t1_tuple_map_sha256"):
        raise AuditError("t1_tuple_map.csv digest mismatch")
    if work_root is not None:
        _verify_t1_reading_records(t1_a3, Path(work_root))


def _pkg_manifest_all_digests(mdata: Mapping[str, object]) -> set[str]:
    deps = cast(Mapping[str, object], mdata.get("dependencies", {}))
    out: set[str] = set()
    for bucket in ("own_keys", "control_keys", "comparator_keys", "twin_keys", "inner_keys"):
        for rec in cast(Sequence[Mapping[str, object]], deps.get(bucket, ())):
            d = rec.get("key_digest")
            if isinstance(d, str) and d:
                out.add(d)
    for d in cast(Sequence[str], deps.get("t1_keys_read", ())):
        out.add(str(d))
    for ds in cast(Mapping[str, Sequence[str]], deps.get("prior_tier_keys_read", {})).values():
        out.update(str(d) for d in ds)
    return out


def _verify_pkg_prior_bundles(
    manifest: Mapping[str, object], prior_bundle_dirs: Mapping[str, Path]
) -> None:
    mc_id = str(manifest["machine_class_id"])
    priors = cast(Mapping[str, Mapping[str, str]], manifest.get("prior_bundle_manifests", {}))
    prior_digests: dict[str, set[str]] = {}
    for ptier, pdir in prior_bundle_dirs.items():
        if ptier not in priors:
            raise AuditError(f"prior bundle {ptier} not cited in manifest prior_bundle_manifests")
        pm_path = Path(pdir) / "manifest.json"
        if not pm_path.is_file():
            raise AuditError(f"missing {ptier} manifest.json at {pm_path}")
        pm_bytes = pm_path.read_bytes()
        if hashlib.sha256(pm_bytes).hexdigest() != priors[ptier].get("manifest_sha256"):
            raise AuditError(f"prior bundle {ptier} manifest SHA-256 mismatch")
        pm_data = cast(dict[str, object], json.loads(pm_bytes.decode("utf-8")))
        if pm_data.get("tier") != ptier or pm_data.get("machine_class_id") != mc_id:
            raise AuditError(f"prior bundle {ptier} tier or machine_class_id mismatch")
        prior_digests[ptier] = _pkg_manifest_all_digests(pm_data)

    deps = cast(Mapping[str, object], manifest.get("dependencies", {}))
    prior_reads = cast(Mapping[str, Sequence[str]], deps.get("prior_tier_keys_read", {}))
    if "PkgH" in prior_reads and "PkgH" in prior_digests:
        missing_h = set(prior_reads["PkgH"]) - prior_digests["PkgH"]
        if missing_h:
            raise AuditError(
                f"prior_tier_keys_read['PkgH'] contains digest absent from PkgH bundle: {sorted(missing_h)[0]}"
            )
    if "PkgH-B" in prior_reads and ("PkgH" in prior_digests or "PkgH-B" in prior_digests):
        auth_b = prior_digests.get("PkgH", set()) | prior_digests.get("PkgH-B", set())
        missing_b = set(prior_reads["PkgH-B"]) - auth_b
        if missing_b:
            raise AuditError(
                f"prior_tier_keys_read['PkgH-B'] contains digest absent from cited PkgH/PkgH-B bundle: {sorted(missing_b)[0]}"
            )


def _verify_pkg_external_citations(
    manifest: Mapping[str, object],
    *,
    t1_a3_manifest_path: Path | None,
    prior_bundle_dirs: Mapping[str, Path] | None,
    work_root: Path | None,
) -> None:
    if t1_a3_manifest_path is not None:
        _verify_pkg_t1_a3_citation(manifest, t1_a3_manifest_path, work_root)
    if manifest.get("tier") == "PkgJ" and (not prior_bundle_dirs or "PkgH" not in prior_bundle_dirs):
        raise AuditError("auditing a PkgJ bundle requires prior_bundle_dirs={'PkgH': ...}")
    if prior_bundle_dirs:
        _verify_pkg_prior_bundles(manifest, prior_bundle_dirs)


def _validate_pkg_fold_provenance(fr: Mapping[str, str], fid: tuple[str, str, int, int]) -> None:
    fb_count = int(fr["edge_is_fallback_count"])
    core_src = fr["core_source"]
    gen = fr["generator"]
    if gen in {"screened", "nonlin"}:
        expected_src = "fallback" if fb_count > 0 else "discovery"
        if core_src != expected_src:
            raise AuditError(f"{gen} fold {fid} core_source={core_src!r} disagrees with fallback={fb_count}")
    elif gen == "twohop" and (core_src != "planted" or fb_count != 0):
        raise AuditError(f"twohop fold {fid} has invalid core_source/fallback")
    elif gen in {"known1hop", "falseedge"} and (core_src != "single" or fb_count != 0):
        raise AuditError(f"{gen} fold {fid} has invalid core_source/fallback")


_RIDGE_ALPHAS: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
_HEX64 = frozenset("0123456789abcdef")
_XFIT_FOLDS = 5


def _is_hex64(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and set(val).issubset(_HEX64)


def _load_and_verify_pkg_folds(
    bundle_dir: Path, manifest: Mapping[str, object]
) -> dict[tuple[str, str, int, int], dict[str, str]]:
    with (bundle_dir / "folds.csv").open("r", encoding="utf-8", newline="") as fh:
        frows = list(csv.DictReader(fh))
    folds_by_id: dict[tuple[str, str, int, int], dict[str, str]] = {}
    for fr in frows:
        fid = (fr["generator"], fr["regime"], int(fr["seed"]), int(fr["n_train"]))
        if fid in folds_by_id:
            raise AuditError(f"duplicate fold entry in folds.csv: {fid}")
        if not _is_hex64(fr.get("heldout_sha256", "")):
            raise AuditError(f"missing or invalid heldout_sha256 in folds.csv for {fid}")
        _validate_pkg_fold_provenance(fr, fid)
        folds_by_id[fid] = fr
    manifest_folds = cast(Sequence[Mapping[str, object]], manifest["folds"])
    if len(manifest_folds) != len(folds_by_id):
        raise AuditError("folds.csv row count disagrees with package manifest folds")
    for mf in manifest_folds:
        fid = (
            str(mf["generator"]),
            str(mf["regime"]),
            int(cast(int, mf["seed"])),
            int(cast(int, mf["n_train"])),
        )
        if fid not in folds_by_id:
            raise AuditError(f"package manifest fold missing from folds.csv: {fid}")
        fm = folds_by_id[fid]
        if (
            fm["fold_sha256"] != mf["fold_sha256"]
            or fm["y_test_sha256"] != mf["y_test_sha256"]
            or fm["heldout_sha256"] != mf.get("heldout_sha256")
        ):
            raise AuditError(f"fold digests in folds.csv disagree with manifest for {fid}")
    return folds_by_id


_HEAD_CONTROL_RULE_TO_LABEL: Mapping[str, str] = {
    "t1_head_fit": "head_only",
    "rjt_head_fit": "head_only_rjt",
    "closed_form_ols": "head_only_frz",
    "closed_form_ridge": "head_only_rfz",
}


def _expected_twin_canonical(levels: Mapping[str, str], sample_size: int) -> str | None:
    if levels.get("G") == "zero":
        return None
    _import_lg_readings()
    import lg_registry as lgr

    twin = lgr.canonicalize({**levels, "G": "zero"})
    return lgr.canonical_string(twin, sample_size=sample_size)


def _verify_pkg_twin_specs(cells_meta: Sequence[Mapping[str, object]]) -> None:
    _import_lg_readings()
    import lg_registry as lgr

    for cspec in cells_meta:
        levels = cast(Mapping[str, str], cspec["levels"])
        bsize = int(cast(int, cspec["sample_size"]))
        expected_cstr = lgr.canonical_string(lgr.canonicalize(levels), sample_size=bsize)
        if cspec.get("canonical_str") != expected_cstr:
            raise AuditError(
                f"cell canonical_str mismatch: got {cspec.get('canonical_str')!r}, expected {expected_cstr!r}"
            )
        expected_mv = lgr.canonical_string(lgr.matched_v1(levels), sample_size=bsize)
        if cspec.get("matched_v1_canonical_str") != expected_mv:
            raise AuditError(
                f"matched_v1_canonical_str mismatch for {expected_cstr}: "
                f"got {cspec.get('matched_v1_canonical_str')!r}, expected {expected_mv!r}"
            )
        prim_map = cast(Mapping[str, str], cspec.get("primary_control_by_gen", {}))
        for gen in cast(Sequence[str], cspec.get("applicable_generators", ())):
            prim_lv = lgr.make_levels(G="m") if gen in ("known1hop", "falseedge") else lgr.V1
            expected_prim = lgr.canonical_string(prim_lv, sample_size=bsize)
            if prim_map.get(gen) != expected_prim:
                raise AuditError(
                    f"primary_control_by_gen[{gen!r}] mismatch for {expected_cstr}: "
                    f"got {prim_map.get(gen)!r}, expected {expected_prim!r}"
                )
        expected = _expected_twin_canonical(levels, bsize)
        if cspec.get("twin_canonical_str") != expected:
            raise AuditError(
                f"twin identity mismatch for {cspec['canonical_str']}: "
                f"got {cspec.get('twin_canonical_str')!r}, expected {expected!r}"
            )
        an_level = str(levels.get("AN", ""))
        try:
            rule = lgr.head_only_control(an_level)
        except ValueError as exc:
            raise AuditError(f"invalid AN level {an_level!r} for {cspec['canonical_str']}") from exc
        expected_head = _HEAD_CONTROL_RULE_TO_LABEL.get(rule)
        if cspec.get("head_only_cell") != expected_head:
            raise AuditError(
                f"head_only_cell mismatch for {cspec['canonical_str']} (AN={an_level}): "
                f"got {cspec.get('head_only_cell')!r}, expected {expected_head!r}"
            )


def _verify_pkg_ok_metrics(
    row: Mapping[str, str],
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    y_arr, ols_arr, ora_arr, raw_arr, cal_arr = arrays
    for arr in arrays:
        if arr.shape != y_arr.shape or not bool(np.isfinite(arr).all()):
            raise AuditError(f"invalid or non-finite array on {row['cell']}")
    mse_raw, mse_cal = _mse(raw_arr, y_arr), _mse(cal_arr, y_arr)
    mse_ols, mse_ora = _mse(ols_arr, y_arr), _mse(ora_arr, y_arr)
    ratio, ratio_cal = mse_raw / mse_ols, mse_cal / mse_ols
    share = None if row["regime"] == "noise" else _recoverable_share(mse_ols, mse_raw, mse_ora)
    share_cal = None if row["regime"] == "noise" else _recoverable_share(mse_ols, mse_cal, mse_ora)
    for col, val in (
        ("mse_raw", mse_raw),
        ("mse_calibrated", mse_cal),
        ("mse_ols_start", mse_ols),
        ("mse_oracle", mse_ora),
        ("ratio", ratio),
        ("ratio_calibrated", ratio_cal),
        ("share", share),
        ("share_calibrated", share_cal),
    ):
        if row[col] != _fmt_float(val):
            raise AuditError(f"recomputed {col} mismatch on {row['cell']}: {row[col]!r} != {_fmt_float(val)!r}")


def _audit_ridge_loocv_pred(
    f_train: np.ndarray, y_train: np.ndarray, f_test: np.ndarray
) -> np.ndarray:
    x_tr = np.asarray(f_train, dtype=np.float64)
    x_te = np.asarray(f_test, dtype=np.float64)
    y_raw = np.asarray(y_train, dtype=np.float64)
    mu = float(y_raw.mean())
    y_tr = y_raw - mu
    n = x_tr.shape[0]
    x_mean = x_tr.mean(axis=0)
    x_std = x_tr.std(axis=0, ddof=0)
    nonzero = x_std > 0.0
    z_tr = np.zeros_like(x_tr, dtype=np.float64)
    z_tr[:, nonzero] = (x_tr[:, nonzero] - x_mean[nonzero]) / x_std[nonzero]
    u, s, vt = np.linalg.svd(z_tr, full_matrices=False)
    y_mean = float(y_tr.mean())
    ut_y = u.T @ (y_tr - y_mean)
    u_sq, s_sq, pos_s = u * u, s * s, s > 0.0
    best_alpha, best_loo = _RIDGE_ALPHAS[0], math.inf
    for alpha in _RIDGE_ALPHAS:
        shrink = np.where(pos_s, s_sq / (s_sq + alpha), 0.0)
        y_hat = y_mean + u @ (shrink * ut_y)
        h_diag = (1.0 / n) + u_sq @ shrink
        loo_err = (y_tr - y_hat) / (1.0 - h_diag)
        loo_mse = float(np.mean(loo_err * loo_err))
        if loo_mse < best_loo:
            best_loo, best_alpha = loo_mse, alpha
    slopes = np.where(nonzero, vt.T @ (np.where(pos_s, s / (s_sq + best_alpha), 0.0) * ut_y), 0.0)
    raw_w = np.where(nonzero, slopes / np.where(nonzero, x_std, 1.0), 0.0)
    raw_b = y_mean - float(np.dot(raw_w, x_mean))
    return (mu + (x_te.astype(np.float32) @ raw_w.astype(np.float32) + np.float32(raw_b))).astype(np.float64)


def _verify_pkg_closed_form_head(
    row: Mapping[str, str],
    npz: Mapping[str, np.ndarray],
    arr_names: set[str],
    fold_meta: Mapping[str, str],
    ols_and_raw: tuple[np.ndarray, np.ndarray],
) -> None:
    anchor_map = {"head_only_frz": "frz", "head_only_rfz": "rfz"}
    anchor = anchor_map.get(row["cell"])
    if anchor is None:
        raise AuditError(f"unexpected closed-form head cell {row['cell']!r}")
    ols_arr, raw_arr = ols_and_raw
    expected_digest = hashlib.sha256(
        json.dumps(
            [
                "closed_form_head",
                anchor,
                row["generator"],
                row["regime"],
                int(row["seed"]),
                int(row["sample_size"]),
                int(ols_arr.size),
                fold_meta["fold_sha256"],
            ],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if row["key_digest"] != expected_digest:
        raise AuditError(f"closed-form head digest mismatch on {row['cell']}: {row['key_digest']}")
    if anchor == "frz":
        if not np.allclose(raw_arr, ols_arr, atol=1e-5, rtol=1e-5):
            raise AuditError(f"head_only_frz pred_raw disagrees with frozen OLS on {row['key_digest']}")
        return
    fpref = f"fold_head__{row['generator']}__{row['regime']}__seed{row['seed']}__b{row['sample_size']}"
    req_names = (f"{fpref}__f_train", f"{fpref}__y_train", f"{fpref}__f_test")
    if not all(k in arr_names for k in req_names):
        raise AuditError(f"head_only_rfz missing fold_head inputs for {row['key_digest']}")
    f_tr, y_tr, f_te = npz[req_names[0]], npz[req_names[1]], npz[req_names[2]]
    mu = float(np.mean(y_tr, dtype=np.float64))
    aug_tr = np.column_stack([np.asarray(f_tr, dtype=np.float64), np.ones(len(y_tr), dtype=np.float64)])
    coef = np.linalg.lstsq(aug_tr, np.asarray(y_tr, dtype=np.float64) - mu, rcond=None)[0]
    ols_check = mu + np.asarray(f_te, dtype=np.float64) @ coef[:-1] + coef[-1]
    if not np.allclose(ols_check, ols_arr, atol=1e-4, rtol=1e-4):
        raise AuditError(f"head_only_rfz fold_head inputs disagree with pred_ols_start on {row['key_digest']}")
    rfz_pred = _audit_ridge_loocv_pred(f_tr, y_tr, f_te)
    if not np.allclose(raw_arr, rfz_pred, atol=1e-4, rtol=1e-4):
        raise AuditError(f"head_only_rfz pred_raw disagrees with recomputed LOOCV ridge on {row['key_digest']}")


def _verify_pkg_one_row(
    row: Mapping[str, str],
    npz: Mapping[str, np.ndarray],
    arr_names: set[str],
    fold_meta: Mapping[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    status = row["status"]
    if status not in _VALID_STATUSES:
        raise AuditError(f"invalid status {status!r} in package rows.csv")
    if (
        row["fold_sha256"] != fold_meta["fold_sha256"]
        or row["y_test_sha256"] != fold_meta["y_test_sha256"]
        or row.get("heldout_sha256") != fold_meta["heldout_sha256"]
    ):
        raise AuditError(f"fold/y_test/heldout digest mismatch on {row['cell']}")
    want = _OK_ARRAYS if status == "ok" else _FAILED_ARRAYS
    for name in want:
        if _pkg_array_key(row, name) not in arr_names:
            raise AuditError(f"missing array {name} for {row['cell']}")
    y_arr = np.ascontiguousarray(npz[_pkg_array_key(row, "y_test")], dtype=np.float64)
    ols_arr = npz[_pkg_array_key(row, "pred_ols_start")]
    ora_arr = npz[_pkg_array_key(row, "pred_oracle")]
    if hashlib.sha256(y_arr.tobytes()).hexdigest() != fold_meta["y_test_sha256"]:
        raise AuditError(f"saved y_test digest disagrees with pre-fit digest for {row['cell']}")
    if status != "ok":
        if any(_pkg_array_key(row, f) in arr_names for f in ("pred_raw", "pred_calibrated")):
            raise AuditError(f"failed row must not carry pred_raw/pred_calibrated: {row['cell']}")
        empty_cols = ("mse_raw", "mse_calibrated", "mse_ols_start", "mse_oracle", "ratio", "ratio_calibrated", "share", "share_calibrated")
        if any(row[col] != "" for col in empty_cols):
            raise AuditError(f"failed row must leave metric columns empty: {row['cell']}")
        return ols_arr, ora_arr

    raw_arr = npz[_pkg_array_key(row, "pred_raw")]
    cal_arr = npz[_pkg_array_key(row, "pred_calibrated")]
    _verify_pkg_ok_metrics(row, (y_arr, ols_arr, ora_arr, raw_arr, cal_arr))
    if row["owner_tier"] == "closed_form":
        _verify_pkg_closed_form_head(row, npz, arr_names, fold_meta, (ols_arr, raw_arr))
    return ols_arr, ora_arr


@functools.lru_cache(maxsize=1)
def _audit_tier_key_owners() -> Mapping[object, str]:
    """Pure-registry first-tier owner map matching ``lg_experiment.tier_key_owner``."""
    _import_lg_readings()
    import lg_registry as lgr

    owners: dict[object, str] = {}
    for _, entry in lgr.iter_tier("T1"):
        if entry.kind == "reference_r1":
            continue
        for gen in entry.generators:
            exp = lgr.expand_cell_keys(entry, generators=(gen,), include_controls=False)
            for fk in (*exp.own, *exp.required):
                if fk.repeat == 0:
                    owners.setdefault(fk.base_key(), "T1")
    for gen in lgr.T1_GENERATORS:
        for reg in lgr.REGIMES:
            owners.setdefault(lgr.FitKey(109, gen, reg, "head", "jnt", "-", 0, -1, 0), "T1")

    for tier in lgr.EXECUTABLE_TIERS:
        if tier == "T1":
            continue
        bsize = 109
        for _, cell in lgr.iter_tier(tier):
            bsize = cell.sample_size
            exp = lgr.expand_cell_keys(cell, include_controls=True)
            for fk in (*exp.own, *exp.required, *exp.controls):
                owners.setdefault(fk.base_key(), tier)
            if cell.levels["G"] != "zero":
                t_lv = lgr.canonicalize({**cell.levels, "G": "zero"})
                for gen in cell.generators:
                    for reg in lgr.REGIMES:
                        tp = lgr.cell_fit_keys(t_lv, gen, reg, sample_size=cell.sample_size)
                        if tp is not None:
                            for fk in (*tp[0], *tp[1]):
                                owners.setdefault(fk.base_key(), tier)
        for sz in (218, 436) if tier == "PkgH-B" else (bsize,):
            for gen in lgr.A3_GENERATORS:
                prim_lv = lgr.make_levels(G="m") if gen in ("known1hop", "falseedge") else lgr.V1
                for reg in lgr.REGIMES:
                    for clv in (prim_lv, lgr.P11):
                        cp = lgr.cell_fit_keys(clv, gen, reg, sample_size=sz)
                        if cp is not None:
                            for fk in (*cp[0], *cp[1]):
                                owners.setdefault(fk.base_key(), tier)
                    owners.setdefault(lgr.FitKey(sz, gen, reg, "head", "jnt", "-", 0, -1, 0), tier)
                    if tier in ("PkgH", "PkgH-B"):
                        owners.setdefault(lgr.FitKey(sz, gen, reg, "head", "rjt", "-", 0, -1, 0), tier)
    return owners


def _audit_role_uses_pkgh(
    role: str, cname: str, gen: str, reg: str, bsize: int
) -> bool:
    _import_lg_readings()
    import lg_readings as lgread
    import lg_registry as lgr

    owners = _audit_tier_key_owners()
    if role == "head_only":
        if cname in ("head_only_frz", "head_only_rfz"):
            return False
        head_cfg = "rjt" if cname == "head_only_rjt" else "jnt"
        fk = lgr.FitKey(bsize, gen, reg, "head", head_cfg, "-", 0, -1, 0)
        return owners.get(fk.base_key()) in {"PkgH", "PkgH-B"}
    lv = lgread._levels_from_canonical(cname)
    pair = lgr.cell_fit_keys(lv, gen, reg, sample_size=bsize)
    if pair is None:
        return False
    return any(owners.get(fk.base_key()) in {"PkgH", "PkgH-B"} for fk in (*pair[0], *pair[1]))


def _audit_effect_depends_on_pkgh(eff: object) -> bool:
    _import_lg_readings()
    import lg_readings as lgread
    import lg_registry as lgr

    spec = cast(lgread.EffectSpec, eff)
    owners = _audit_tier_key_owners()
    for cstr, bsize in (
        (spec.cell_a_canonical, spec.cell_a_sample_size),
        (spec.cell_b_canonical, spec.cell_b_sample_size),
    ):
        lv = lgread._levels_from_canonical(cstr)
        prim_lv = lgr.make_levels(G="m") if spec.generator in ("known1hop", "falseedge") else lgr.V1
        support_levels = [lv, prim_lv, lgr.matched_v1(lv), dict(lgr.P11)]
        if lv["G"] != "zero":
            support_levels.append(lgr.canonicalize({**lv, "G": "zero"}))
        for slv in support_levels:
            pair = lgr.cell_fit_keys(slv, spec.generator, spec.regime, sample_size=bsize)
            if pair is not None:
                for fk in (*pair[0], *pair[1]):
                    if owners.get(fk.base_key()) in {"PkgH", "PkgH-B"}:
                        return True
        an_level = lv["AN"]
        if an_level not in ("frz", "rfz"):
            hk = lgr.FitKey(bsize, spec.generator, spec.regime, "head", an_level, "-", 0, -1, 0)
            if owners.get(hk.base_key()) in {"PkgH", "PkgH-B"}:
                return True
    return False


def _load_pkgh_sealed_seeds(
    manifest: Mapping[str, object],
    prior_bundle_dirs: Mapping[str, Path] | None,
) -> frozenset[int] | None:
    if manifest.get("tier") != "PkgJ" or not prior_bundle_dirs or "PkgH" not in prior_bundle_dirs:
        return None
    h_man = cast(
        Mapping[str, object],
        json.loads((Path(prior_bundle_dirs["PkgH"]) / "manifest.json").read_text(encoding="utf-8")),
    )
    return frozenset(int(s) for s in cast(Sequence[int], h_man.get("published_seeds", ())))


def _expected_pkg_roles(
    manifest: Mapping[str, object],
    *,
    pkgh_sealed_seeds: frozenset[int] | None = None,
) -> tuple[
    set[tuple[str, str, str, str, int, int]],
    set[tuple[str, str, str, str, int, int]],
    set[tuple[str, str, str, str, int, int]],
]:
    _import_lg_readings()
    import lg_registry as lgr

    pub_seeds = tuple(int(s) for s in cast(Sequence[int], manifest["published_seeds"]))
    pending_shrunk = cast(Mapping[str, object], manifest.get("pending_shrunk_cells", {}))
    required: set[tuple[str, str, str, str, int, int]] = set()
    optional: set[tuple[str, str, str, str, int, int]] = set()
    forbidden_unsealed: set[tuple[str, str, str, str, int, int]] = set()
    for cspec in cast(Sequence[Mapping[str, object]], manifest["cells"]):
        cstr = str(cspec["canonical_str"])
        bsize = int(cast(int, cspec["sample_size"]))
        prim_map = cast(Mapping[str, str], cspec["primary_control_by_gen"])
        mv_cstr = str(cspec["matched_v1_canonical_str"])
        p11_cstr = lgr.canonical_string(dict(lgr.P11), sample_size=bsize)
        head_c = str(cspec["head_only_cell"])
        twin_c = cast(str | None, cspec["twin_canonical_str"])
        for gen in cast(Sequence[str], cspec["applicable_generators"]):
            checks: list[tuple[str, str, bool]] = [
                ("primary_control", prim_map[gen], True),
                ("matched_v1", mv_cstr, True),
                ("p11", p11_cstr, True),
                ("head_only", head_c, True),
                ("cell", cstr, cstr not in pending_shrunk),
            ]
            if twin_c is not None:
                checks.append(("twin", twin_c, twin_c not in pending_shrunk))
            for reg in _REGIMES:
                for s in pub_seeds:
                    for role, cname, is_req in checks:
                        rkey = (role, cname, str(gen), reg, s, bsize)
                        unsealed_h = (
                            pkgh_sealed_seeds is not None
                            and s not in pkgh_sealed_seeds
                            and _audit_role_uses_pkgh(role, cname, str(gen), reg, bsize)
                        )
                        if unsealed_h:
                            forbidden_unsealed.add(rkey)
                        elif is_req:
                            required.add(rkey)
                        else:
                            optional.add(rkey)
    return required, optional, forbidden_unsealed


def _check_pkg_required_roles(
    manifest: Mapping[str, object],
    present_roles: set[tuple[str, str, str, str, int, int]],
    *,
    pkgh_sealed_seeds: frozenset[int] | None = None,
) -> None:
    required, optional, forbidden_unsealed = _expected_pkg_roles(
        manifest, pkgh_sealed_seeds=pkgh_sealed_seeds
    )
    leaked = sorted(present_roles & forbidden_unsealed)
    if leaked:
        role, cname, gen, reg, s, bsize = leaked[0]
        raise AuditError(
            f"unsealed PkgH {role} row {cname} leaked into PkgJ on {(gen, reg, s, bsize)}"
        )
    missing = sorted(required - present_roles)
    if missing:
        role, cname, gen, reg, s, bsize = missing[0]
        raise AuditError(f"missing required {role} row {cname} on {(gen, reg, s, bsize)}")
    unexpected = sorted(present_roles - (required | optional))
    if unexpected:
        role, cname, gen, reg, s, bsize = unexpected[0]
        raise AuditError(f"unexpected {role} row {cname} outside package spec on {(gen, reg, s, bsize)}")


def _verify_pkg_rows_and_arrays(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    folds_by_id: Mapping[tuple[str, str, int, int], dict[str, str]],
    *,
    pkgh_sealed_seeds: frozenset[int] | None = None,
) -> list[dict[str, str]]:
    with (bundle_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    fold_refs: dict[tuple[str, str, int, int], tuple[np.ndarray, np.ndarray]] = {}
    closed_form_refs: list[tuple[tuple[str, str, int, int], np.ndarray, np.ndarray]] = []
    seen_keys: set[tuple[str, str, str, str, int, int, int, str]] = set()
    present_roles: set[tuple[str, str, str, str, int, int]] = set()
    with np.load(bundle_dir / "arrays.npz", allow_pickle=False) as npz:
        arr_names = set(npz.files)
        for row in rows:
            if row["cell"] != row["canonical_str"]:
                raise AuditError(
                    f"row identity mismatch on role={row['role']!r}: "
                    f"cell={row['cell']!r} != canonical_str={row['canonical_str']!r}"
                )
            rk = (
                row["role"], row["cell"], row["generator"], row["regime"],
                int(row["seed"]), int(row["sample_size"]), int(row["draw"]), row["cut"],
            )
            if rk in seen_keys:
                raise AuditError(f"duplicate row key in package rows.csv: {rk}")
            seen_keys.add(rk)
            fid = (row["generator"], row["regime"], int(row["seed"]), int(row["sample_size"]))
            if fid not in folds_by_id:
                raise AuditError(f"package row references unknown fold {fid}")
            ols_arr, ora_arr = _verify_pkg_one_row(row, npz, arr_names, folds_by_id[fid])
            if row["owner_tier"] == "closed_form":
                closed_form_refs.append((fid, ols_arr.copy(), ora_arr.copy()))
            elif fid in fold_refs:
                ref_ols, ref_ora = fold_refs[fid]
                if not np.array_equal(ols_arr, ref_ols) or not np.array_equal(ora_arr, ref_ora):
                    raise AuditError(f"pred_ols_start/pred_oracle differs across cells on fold {fid}")
            else:
                fold_refs[fid] = (ols_arr.copy(), ora_arr.copy())
            present_roles.add((row["role"], row["cell"], row["generator"], row["regime"], int(row["seed"]), int(row["sample_size"])))
    for fid, ols_arr, ora_arr in closed_form_refs:
        if fid in fold_refs:
            ref_ols, ref_ora = fold_refs[fid]
            if (
                ols_arr.shape != ref_ols.shape
                or not np.allclose(ols_arr, ref_ols, rtol=0.0, atol=1e-6)
                or not np.array_equal(ora_arr, ref_ora)
            ):
                raise AuditError(f"pred_ols_start/pred_oracle differs across cells on fold {fid}")
        else:
            fold_refs[fid] = (ols_arr, ora_arr)
    _check_pkg_required_roles(manifest, present_roles, pkgh_sealed_seeds=pkgh_sealed_seeds)
    return rows


def _agg_pkg_draws(rows: Sequence[Mapping[str, str]]) -> tuple[str, float | None, float | None]:
    if not rows:
        return "missing", None, None
    if any(r["status"] != "ok" for r in rows):
        return _V_FAILED_FIT, None, None
    ratios = [float(r["ratio"]) for r in rows]
    shares = [float(r["share"]) for r in rows if r["share"] != ""]
    return "ok", _exact_mean(ratios), (_exact_mean(shares) if len(shares) == len(rows) else None)


def _audit_pkg_share_gate(
    cell_s: Sequence[tuple[str, float | None, float | None]],
    ctrl_s: Sequence[tuple[str, float | None, float | None]],
    *,
    is_lift: bool,
) -> str:
    if any(st == "missing" for st, _, _ in (*cell_s, *ctrl_s)):
        return "incomplete"
    if any(st != "ok" for st, _, _ in (*cell_s, *ctrl_s)):
        return _V_FAILED_FIT
    deltas = [
        float(cs) - float(ks)
        for (_, _, cs), (_, _, ks) in zip(cell_s, ctrl_s, strict=True)
        if cs is not None and ks is not None
    ]
    if len(deltas) < SEEDS_POSITIVE_MIN:
        return _V_NOT_EVAL
    mean_d = _exact_mean(deltas)
    if is_lift:
        return _V_PASS if (mean_d >= LIFT_MIN and sum(1 for d in deltas if d > 0.0) >= SEEDS_POSITIVE_MIN) else _V_FAIL
    return _V_PASS if mean_d >= NO_HARM else _V_FAIL


def _audit_pkg_noise_gate(
    cell_s: Sequence[tuple[str, float | None, float | None]],
    ctrl_s: Sequence[tuple[str, float | None, float | None]],
) -> tuple[str, bool]:
    if any(st == "missing" for st, _, _ in (*cell_s, *ctrl_s)):
        return "incomplete", False
    if any(st != "ok" for st, _, _ in (*cell_s, *ctrl_s)):
        return _V_FAILED_FIT, False
    c_rat = [float(cast(float, r)) for _, r, _ in cell_s]
    k_rat = [float(cast(float, r)) for _, r, _ in ctrl_s]
    mean_rat = _exact_mean(c_rat)
    mean_diff = _exact_mean([c - k for c, k in zip(c_rat, k_rat, strict=True)])
    return (
        _V_PASS if (mean_rat <= X_NOISE_MAX and mean_diff <= NOISE_PAIRED_TOL) else _V_FAIL,
        mean_rat <= NOISE_MAX,
    )


def _recompute_pkg_verdicts(
    manifest: Mapping[str, object], rows: Sequence[Mapping[str, str]]
) -> dict[str, dict[str, object]]:
    by_key: dict[tuple[str, str, str, str, int, int], list[Mapping[str, str]]] = {}
    for r in rows:
        k = (r["role"], r["cell"], r["generator"], r["regime"], int(r["seed"]), int(r["sample_size"]))
        by_key.setdefault(k, []).append(r)
    pub_status = str(manifest["publication_status"])
    pub_seeds = tuple(sorted(int(s) for s in cast(Sequence[int], manifest["published_seeds"])))
    is_dev = pub_status in {"DEV_COMPLETE", "FIXTURE_DEV_COMPLETE"}
    is_inc = pub_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE "))
    pending_shrunk = cast(Mapping[str, object], manifest.get("pending_shrunk_cells", {}))
    verdicts: dict[str, dict[str, object]] = {}

    for cspec in cast(Sequence[Mapping[str, object]], manifest["cells"]):
        cstr = str(cspec["canonical_str"])
        bsize = int(cast(int, cspec["sample_size"]))
        app_gens = tuple(str(g) for g in cast(Sequence[str], cspec["applicable_generators"]))
        prim_by_gen = cast(Mapping[str, str], cspec["primary_control_by_gen"])
        if cstr in pending_shrunk:
            verdicts[cstr] = {
                "cell": cstr,
                "status": "exploratory",
                "legacy_candidate": False,
                "criterion_changed_post_result": True,
                "confirmatory": False,
                "verdict_status": "pending",
                "gates": {"X-M": "pending", "X-S": "pending", "X-N": "pending"},
                "per_generator": {
                    g: {"X-M": "pending", "X-S": "pending", "X-N": "pending", "noise_102_pass": False}
                    for g in app_gens
                },
                "exploratory_supported": False,
            }
            continue
        if is_dev or is_inc:
            uv = _V_UNEVAL_DEV if is_dev else _V_UNEVAL_INC
            verdicts[cstr] = {
                "cell": cstr,
                "status": "exploratory",
                "legacy_candidate": False,
                "criterion_changed_post_result": True,
                "confirmatory": False,
                "verdict_status": "unevaluated_dev" if is_dev else "incomplete",
                "gates": {"X-M": uv, "X-S": uv, "X-N": uv},
                "per_generator": {g: {"X-M": uv, "X-S": uv, "X-N": uv, "noise_102_pass": False} for g in app_gens},
                "exploratory_supported": False,
            }
            continue

        _import_lg_readings()
        import lg_registry as lgr

        mv_cstr = str(cspec["matched_v1_canonical_str"])
        head_c = str(cspec["head_only_cell"])
        twin_c = cast(str | None, cspec["twin_canonical_str"])
        p11_cstr = lgr.canonical_string(dict(lgr.P11), sample_size=bsize)

        def _has_complete_support(gen: str, reg: str, seed: int) -> bool:
            req_roles = [
                ("cell", cstr),
                ("primary_control", prim_by_gen[gen]),
                ("matched_v1", mv_cstr),
                ("p11", p11_cstr),
                ("head_only", head_c),
            ]
            if twin_c is not None and twin_c not in pending_shrunk:
                req_roles.append(("twin", twin_c))
            return all((role, cname, gen, reg, seed, bsize) in by_key for role, cname in req_roles)

        per_gen: dict[str, dict[str, object]] = {}
        xm_l: list[str] = []
        xs_l: list[str] = []
        xn_l: list[str] = []
        for g in app_gens:
            kc = prim_by_gen[g]
            xm = _audit_pkg_share_gate(
                [
                    _agg_pkg_draws(by_key.get(("cell", cstr, g, "moderate", s, bsize), ()))
                    if _has_complete_support(g, "moderate", s)
                    else ("missing", None, None)
                    for s in pub_seeds
                ],
                [_agg_pkg_draws(by_key.get(("primary_control", kc, g, "moderate", s, bsize), ())) for s in pub_seeds],
                is_lift=True,
            )
            xs = _audit_pkg_share_gate(
                [
                    _agg_pkg_draws(by_key.get(("cell", cstr, g, "strong", s, bsize), ()))
                    if _has_complete_support(g, "strong", s)
                    else ("missing", None, None)
                    for s in pub_seeds
                ],
                [_agg_pkg_draws(by_key.get(("primary_control", kc, g, "strong", s, bsize), ())) for s in pub_seeds],
                is_lift=False,
            )
            xn, n102 = _audit_pkg_noise_gate(
                [
                    _agg_pkg_draws(by_key.get(("cell", cstr, g, "noise", s, bsize), ()))
                    if _has_complete_support(g, "noise", s)
                    else ("missing", None, None)
                    for s in pub_seeds
                ],
                [_agg_pkg_draws(by_key.get(("primary_control", kc, g, "noise", s, bsize), ())) for s in pub_seeds],
            )
            per_gen[g] = {"X-M": xm, "X-S": xs, "X-N": xn, "noise_102_pass": n102}
            xm_l.append(xm)
            xs_l.append(xs)
            xn_l.append(xn)

        gates = {
            "X-M": "incomplete" if "incomplete" in xm_l else _combine_verdicts(xm_l),
            "X-S": "incomplete" if "incomplete" in xs_l else _combine_verdicts(xs_l),
            "X-N": "incomplete" if "incomplete" in xn_l else _combine_verdicts(xn_l),
        }
        v_status = "incomplete" if any(v in {"incomplete", _V_NOT_EVAL} for v in gates.values()) else "complete"
        supported = v_status == "complete" and all(gates[k] == _V_PASS for k in ("X-M", "X-S", "X-N"))
        verdicts[cstr] = {
            "cell": cstr,
            "status": "exploratory",
            "legacy_candidate": False,
            "criterion_changed_post_result": True,
            "confirmatory": False,
            "verdict_status": v_status,
            "gates": gates,
            "per_generator": per_gen,
            "exploratory_supported": supported,
        }
    return verdicts


def _audit_verify_pkg_dependencies(
    manifest: Mapping[str, object], rows: Sequence[Mapping[str, str]]
) -> None:
    deps = cast(Mapping[str, object], manifest.get("dependencies", {}))
    row_digests_by_bucket: dict[str, set[str]] = {
        "own_keys": set(),
        "control_keys": set(),
        "comparator_keys": set(),
        "twin_keys": set(),
    }
    role_map = {
        "cell": "own_keys",
        "matched_v1": "control_keys",
        "head_only": "control_keys",
        "primary_control": "comparator_keys",
        "p11": "comparator_keys",
        "twin": "twin_keys",
    }
    for r in rows:
        b = role_map.get(r["role"])
        if b is not None:
            row_digests_by_bucket[b].add(r["key_digest"])
    expected_inners: set[str] = set()
    for bname, row_set in row_digests_by_bucket.items():
        recs = cast(Sequence[Mapping[str, object]], deps.get(bname, ()))
        recorded_set = {str(rec["key_digest"]) for rec in recs}
        shrunk_bases = {
            str(rec["base_key_digest"])
            for rec in recs
            if rec.get("s_level") in {"xs", "xr"} and rec.get("base_key_digest")
        }
        expected_set = row_set | shrunk_bases
        if recorded_set != expected_set:
            raise AuditError(
                f"manifest dependencies[{bname!r}] digests disagree with rows.csv "
                f"(missing={len(expected_set - recorded_set)}, extra={len(recorded_set - expected_set)})"
            )
        for rec in recs:
            expected_inners.update(str(d) for d in cast(Sequence[str], rec.get("inner_key_digests", ())))
    recorded_inners = {
        str(rec["key_digest"])
        for rec in cast(Sequence[Mapping[str, object]], deps.get("inner_keys", ()))
    }
    if recorded_inners != expected_inners:
        raise AuditError(
            f"manifest dependencies['inner_keys'] disagrees with shrunk dep records "
            f"(missing={len(expected_inners - recorded_inners)}, extra={len(recorded_inners - expected_inners)})"
        )


def _load_verified_checkpoint(
    work_root: Path, digest: str
) -> tuple[dict[str, object], dict[str, object], dict[str, np.ndarray]]:
    cdir = work_root / "checkpoints" / digest[:2] / digest
    for fname in ("meta.json", "row.json", "arrays.npz"):
        if not (cdir / fname).is_file():
            raise AuditError(f"post-seal checkpoint corruption for key {digest}: missing {fname}")
    meta = cast(dict[str, object], json.loads((cdir / "meta.json").read_text(encoding="utf-8")))
    if meta.get("key_digest") != digest:
        raise AuditError(f"post-seal checkpoint corruption for key {digest}: key_digest mismatch")
    exec_id = meta.get("execution_id")
    mc_id = meta.get("machine_class_id")
    if not isinstance(exec_id, Mapping) or not _is_hex64(mc_id):
        raise AuditError(f"post-seal checkpoint corruption for key {digest}: invalid execution_id or machine_class_id")
    recomp_self = hashlib.sha256(
        json.dumps(
            {"execution_id": exec_id, "machine_class_id": mc_id},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if recomp_self != digest:
        raise AuditError(f"post-seal checkpoint corruption for key {digest}: execution_id digest mismatch")
    row_bytes = (cdir / "row.json").read_bytes()
    arr_bytes = (cdir / "arrays.npz").read_bytes()
    if hashlib.sha256(row_bytes).hexdigest() != meta.get("row_sha256"):
        raise AuditError(f"post-seal checkpoint corruption for key {digest}: row_sha256 mismatch")
    if hashlib.sha256(arr_bytes).hexdigest() != meta.get("arrays_sha256"):
        raise AuditError(f"post-seal checkpoint corruption for key {digest}: arrays_sha256 mismatch")
    if "readings_sha256" in meta:
        r_path = cdir / "readings.json"
        if not r_path.is_file():
            raise AuditError(f"post-seal checkpoint corruption for key {digest}: missing readings.json")
        if hashlib.sha256(r_path.read_bytes()).hexdigest() != meta.get("readings_sha256"):
            raise AuditError(f"post-seal checkpoint corruption for key {digest}: readings_sha256 mismatch")
    row = cast(dict[str, object], json.loads(row_bytes.decode("utf-8")))
    with np.load(cdir / "arrays.npz", allow_pickle=False) as npz:
        arrays = {k: np.asarray(npz[k]) for k in npz.files}
    return meta, row, arrays


def _checkpoint_is_valid_on_disk(work_root: Path, digest: str) -> bool:
    try:
        _load_verified_checkpoint(work_root, digest)
    except (AuditError, OSError, ValueError):
        return False
    return True


def _recompute_shrunk_pred_with_c(
    work_root: Path,
    base_digest: str,
    inner_digests: Sequence[str],
    s_level: str,
) -> tuple[float, float, np.ndarray] | None:
    _, base_row, base_arr = _load_verified_checkpoint(work_root, base_digest)
    if base_row.get("status") != "ok":
        return None
    inner_loaded = [_load_verified_checkpoint(work_root, d) for d in inner_digests]
    if any(ir.get("status") != "ok" for _, ir, _ in inner_loaded):
        return None
    n_train = int(base_arr["g_train"].size)
    oof_g = np.empty(n_train, dtype=np.float64)
    oof_r = np.empty(n_train, dtype=np.float64)
    oof_s = np.empty(n_train, dtype=np.float64)
    for k, (_, ir, ia) in enumerate(inner_loaded):
        val_mask = (np.arange(n_train) % _XFIT_FOLDS) == k
        oof_g[val_mask] = np.asarray(ia["g_test"], dtype=np.float64)
        oof_r[val_mask] = np.asarray(ia["y_test"], dtype=np.float64) - np.asarray(
            ia["pred_head"], dtype=np.float64
        )
        oof_s[val_mask] = float(cast(float, ir["target_scale"]))
    sg = oof_s * oof_g
    denom = float(np.dot(sg, sg))
    c_raw = 0.0 if denom == 0.0 else float(np.dot(oof_r, sg) / denom)
    c_max = 1.0 if s_level == "xs" else 3.0
    c_val = float(np.clip(c_raw, 0.0, c_max))
    mean_f32 = np.float32(cast(float, base_row["target_mean"]))
    scale_f32 = np.float32(cast(float, base_row["target_scale"]))
    g_te = np.asarray(base_arr["g_test"], dtype=np.float32)
    lin_te = np.asarray(base_arr["linear_terms"], dtype=np.float32)
    g_test_s = np.zeros_like(g_te) if c_val == 0.0 else (np.float32(c_val) * g_te).astype(np.float32, copy=False)
    pred = ((mean_f32 + scale_f32 * g_test_s) + lin_te).astype(np.float32, copy=False)
    return c_raw, c_val, pred


def _recompute_shrunk_pred_raw(
    work_root: Path,
    base_digest: str,
    inner_digests: Sequence[str],
    s_level: str,
) -> np.ndarray | None:
    res = _recompute_shrunk_pred_with_c(work_root, base_digest, inner_digests, s_level)
    return None if res is None else res[2]


def _expected_fit_keys_for_row(
    r: Mapping[str, str],
) -> tuple[str | None, object, tuple[object, ...]]:
    """Derive expected registry FitKey(s) for a published package row: ``(s_level, primary_fk, inner_fks)``."""
    _import_lg_readings()
    import lg_readings as lgread
    import lg_registry as lgr

    role = r["role"]
    gen = r["generator"]
    reg = r["regime"]
    bsize = int(r["sample_size"])
    draw = int(r["draw"])
    if r["cell"] != r["canonical_str"]:
        raise AuditError(
            f"row identity mismatch on role={role!r}: cell={r['cell']!r} != canonical_str={r['canonical_str']!r}"
        )
    if role == "head_only":
        if r["cell"] not in ("head_only", "head_only_rjt"):
            raise AuditError(f"unexpected non-closed-form head_only cell {r['cell']!r}")
        head_cfg = "rjt" if r["cell"] == "head_only_rjt" else "jnt"
        return None, lgr.FitKey(bsize, gen, reg, "head", head_cfg, "-", 0, -1, 0), ()
    try:
        lv = lgread._levels_from_canonical(r["canonical_str"])
    except ValueError as exc:
        raise AuditError(f"malformed canonical_str {r['canonical_str']!r} on row: {exc}") from exc
    expected_cstr = lgr.canonical_string(lgr.canonicalize(lv), sample_size=bsize)
    if r["canonical_str"] != expected_cstr:
        raise AuditError(
            f"non-canonical row identity {r['canonical_str']!r} != expected {expected_cstr!r} for B={bsize}"
        )
    pair = lgr.cell_fit_keys(lv, gen, reg, sample_size=bsize)
    if pair is None:
        raise AuditError(
            f"row {r['canonical_str']!r} is not applicable on ({gen}, {reg}, B={bsize})"
        )
    own, req = pair
    s_level = lv["S"]
    if s_level in ("xs", "xr"):
        base_matches = [fk for fk in req if fk.kind == "full" and fk.draw == draw]
        inners = tuple(
            sorted(
                (fk for fk in own if fk.kind == "inner" and fk.draw == draw),
                key=lambda x: x.inner_split,
            )
        )
        if len(base_matches) != 1 or len(inners) != _XFIT_FOLDS:
            raise AuditError(
                f"expected 1 base + {_XFIT_FOLDS} inner FitKeys for shrunk row {r['canonical_str']!r}"
            )
        return s_level, base_matches[0], inners
    full_matches = [fk for fk in own if fk.kind == "full" and fk.draw == draw]
    if len(full_matches) != 1:
        raise AuditError(
            f"expected 1 full FitKey for {r['canonical_str']!r} on ({gen}, {reg}, B={bsize}, draw={draw})"
        )
    return None, full_matches[0], ()


def _authenticate_checkpoint_identity(
    meta: Mapping[str, object],
    digest: str,
    expected_fk: object,
    seed: int,
    mc_id: str,
    *,
    owner_tier: str | None = None,
    t1_key_map: Mapping[str, Mapping[str, object]] | None = None,
    expected_n_test: int | None = None,
) -> None:
    """Bind checkpoint ``meta.json`` and ``digest`` cryptographically to ``expected_fk`` and ``mc_id``."""
    _import_lg_readings()
    import lg_registry as lgr

    fk = cast(lgr.FitKey, expected_fk)
    if meta.get("machine_class_id") != mc_id:
        raise AuditError(f"checkpoint {digest} machine_class_id {meta.get('machine_class_id')!r} != {mc_id!r}")
    if meta.get("key_digest") != digest:
        raise AuditError(f"checkpoint {digest} meta key_digest mismatch: {meta.get('key_digest')!r}")
    exec_id = meta.get("execution_id")
    if not isinstance(exec_id, Mapping):
        raise AuditError(f"checkpoint {digest} missing execution_id mapping")
    recomp_self = hashlib.sha256(
        json.dumps(
            {"execution_id": exec_id, "machine_class_id": mc_id},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if recomp_self != digest:
        raise AuditError(f"checkpoint {digest} execution_id digest mismatch ({recomp_self})")
    if expected_n_test is not None and int(cast(int, meta.get("n_test", -1))) != expected_n_test:
        raise AuditError(
            f"checkpoint {digest} n_test {meta.get('n_test')!r} != expected {expected_n_test}"
        )
    fk_str = lgr.fit_key_canonical_str(fk.base_key())
    t1_mkey = f"{fk_str}@s{seed}" if fk.repeat == 0 else f"{fk_str}|r{fk.repeat}@s{seed}"
    fk_payload = exec_id.get("fit_key")
    if not isinstance(fk_payload, Mapping):
        raise AuditError(f"checkpoint {digest} execution_id missing fit_key mapping")
    needs_t1_map = owner_tier == "T1" or "registry_fit_key" not in fk_payload
    if needs_t1_map:
        if t1_key_map is None:
            raise AuditError(
                f"T1 checkpoint {digest} for {t1_mkey} requires authenticated t1_a3_manifest t1_key_map"
            )
        entry = t1_key_map.get(t1_mkey)
        if entry is None:
            raise AuditError(f"T1 key {t1_mkey} absent from sealed t1_a3_manifest t1_key_map")
        if entry.get("key_digest") != digest:
            raise AuditError(
                f"T1 checkpoint {digest} disagrees with sealed t1_key_map {entry.get('key_digest')!r} for {t1_mkey}"
            )
    elif t1_key_map is not None and t1_mkey in t1_key_map:
        entry = t1_key_map[t1_mkey]
        if entry.get("key_digest") != digest:
            raise AuditError(
                f"T1 checkpoint {digest} disagrees with sealed t1_key_map {entry.get('key_digest')!r} for {t1_mkey}"
            )
    if "registry_fit_key" in fk_payload:
        kind = "cut" if "|" in fk.edge_token else fk.kind
        expected_exec = {
            "fit_key": {
                "registry_fit_key": fk_str,
                "n_train": fk.sample_size,
                "n_test": int(cast(int, meta["n_test"])),
                "fit_config": meta["fit_config"],
                "seed": seed,
                "generator": fk.generator,
                "regime": fk.regime,
                "kind": kind,
                "draw": fk.draw,
                "edge_token": fk.edge_token,
                "inner_split": fk.inner_split,
            },
            "repeat": fk.repeat,
        }
        expected_digest = hashlib.sha256(
            json.dumps(
                {"execution_id": expected_exec, "machine_class_id": mc_id},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if dict(exec_id) != expected_exec or digest != expected_digest:
            raise AuditError(
                f"checkpoint {digest} execution_id disagrees with expected FitKey {fk_str} "
                f"(expected digest {expected_digest})"
            )


def _check_audit_ckpt_provenance(
    manifest: Mapping[str, object] | None,
    meta: Mapping[str, object],
    fit_pin: object | None,
) -> None:
    if manifest is None:
        return
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    import lg_fitpin as lgfp

    try:
        lgfp.verify_audit_checkpoint_provenance(
            manifest, meta, cast(lgfp.VerifiedFitPin | None, fit_pin)
        )
    except lgfp.FitPinError as exc:
        raise AuditError(str(exc)) from exc


def _verify_one_shrunk_dep(
    work_root: Path,
    rec: Mapping[str, object],
    rows_by_digest: Mapping[str, Sequence[Mapping[str, str]]],
    npz: Mapping[str, np.ndarray],
    *,
    mc_id: str,
    t1_key_map: Mapping[str, Mapping[str, object]] | None,
    manifest: Mapping[str, object] | None = None,
    fit_pin: object | None = None,
) -> None:
    digest = str(rec["key_digest"])
    s_level = str(rec["s_level"])
    base_d = str(rec.get("base_key_digest", ""))
    inners = tuple(str(d) for d in cast(Sequence[str], rec.get("inner_key_digests", ())))
    if not _is_hex64(base_d) or len(inners) != _XFIT_FOLDS:
        raise AuditError(f"shrunk dep {digest} ({s_level}) missing base_key_digest or 5 inner_key_digests")
    expected_shrunk_d = hashlib.sha256(
        json.dumps(["shrunk_derived", s_level, base_d, list(inners)], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if digest != expected_shrunk_d:
        raise AuditError(
            f"shrunk dep digest {digest} disagrees with expected shrunk_derived digest {expected_shrunk_d}"
        )
    matched_rows = rows_by_digest.get(digest, ())
    base_meta, _, _ = _load_verified_checkpoint(work_root, base_d)
    _check_audit_ckpt_provenance(manifest, base_meta, fit_pin)
    inner_metas = [_load_verified_checkpoint(work_root, d)[0] for d in inners]
    for imeta in inner_metas:
        _check_audit_ckpt_provenance(manifest, imeta, fit_pin)
    for r in matched_rows:
        row_s, base_fk, inner_fks = _expected_fit_keys_for_row(r)
        if row_s != s_level:
            raise AuditError(
                f"shrunk dep {digest} s_level {s_level!r} disagrees with row {r['canonical_str']!r} ({row_s!r})"
            )
        seed = int(r["seed"])
        y_len = int(np.asarray(npz[_pkg_array_key(r, "y_test")]).size)
        _authenticate_checkpoint_identity(
            base_meta, base_d, base_fk, seed, mc_id, t1_key_map=t1_key_map, expected_n_test=y_len
        )
        if base_meta.get("fold_sha256") != r["fold_sha256"]:
            raise AuditError(f"shrunk base checkpoint {base_d} fold_sha256 mismatch on {digest}")
        for k, (imeta, idig, ifk) in enumerate(zip(inner_metas, inners, inner_fks, strict=True)):
            _authenticate_checkpoint_identity(
                imeta, idig, ifk, seed, mc_id, t1_key_map=t1_key_map
            )
    recomp = _recompute_shrunk_pred_raw(work_root, base_d, inners, s_level)
    for r in matched_rows:
        if r["status"] != "ok":
            if recomp is not None:
                raise AuditError(f"shrunk row {digest} marked failed but base+inners are ok")
            continue
        if recomp is None:
            raise AuditError(f"shrunk row {digest} marked ok but base or inner checkpoint failed")
        pub_pred = np.asarray(npz[_pkg_array_key(r, "pred_raw")], dtype=np.float64)
        if not np.allclose(pub_pred, recomp.astype(np.float64), atol=1e-5, rtol=1e-5):
            raise AuditError(
                f"shrunk ({s_level}) pred_raw for key {digest} disagrees with reconstruction from base+5 inners"
            )


def _verify_one_work_checkpoint_row(
    wpath: Path,
    r: Mapping[str, str],
    tier: str,
    npz: Mapping[str, np.ndarray],
    *,
    mc_id: str,
    t1_key_map: Mapping[str, Mapping[str, object]] | None,
    ckpt_loader: object | None = None,
    manifest: Mapping[str, object] | None = None,
    fit_pin: object | None = None,
) -> None:
    d = r["key_digest"]
    row_s, expected_fk, _ = _expected_fit_keys_for_row(r)
    if row_s in ("xs", "xr"):
        raise AuditError(
            f"shrunk ({row_s}) row {r['canonical_str']!r} (key {d}) missing required shrunk dependency record"
        )
    cdir = wpath / "checkpoints" / d[:2] / d
    if not cdir.exists():
        if r["owner_tier"] == tier:
            raise AuditError(f"post-seal checkpoint corruption for key {d}: checkpoint directory missing")
        return
    meta, ckpt_row, ckpt_arr = (
        ckpt_loader(d) if callable(ckpt_loader) else _load_verified_checkpoint(wpath, d)
    )
    _check_audit_ckpt_provenance(manifest, meta, fit_pin)
    y_len = int(np.asarray(npz[_pkg_array_key(r, "y_test")]).size)
    _authenticate_checkpoint_identity(
        meta,
        d,
        expected_fk,
        int(r["seed"]),
        mc_id,
        owner_tier=r["owner_tier"],
        t1_key_map=t1_key_map,
        expected_n_test=y_len,
    )
    if meta.get("fold_sha256") != r["fold_sha256"]:
        raise AuditError(f"post-seal checkpoint corruption for key {d}: fold_sha256 mismatch")
    if meta.get("status") != r["status"] or ckpt_row.get("status") != r["status"]:
        raise AuditError(
            f"post-seal checkpoint corruption for key {d}: checkpoint status disagrees with sealed bundle"
        )
    if r["status"] == "ok":
        pub_pred = np.asarray(npz[_pkg_array_key(r, "pred_raw")])
        ckpt_pred = ckpt_arr.get("pred_raw")
        if ckpt_pred is None or not np.array_equal(pub_pred, ckpt_pred):
            raise AuditError(
                f"post-seal checkpoint corruption for key {d}: checkpoint pred_raw disagrees with sealed bundle"
            )
    else:
        exp_err = "" if ckpt_row.get("error_type") is None else str(ckpt_row.get("error_type"))
        exp_ep = "" if ckpt_row.get("epoch_failed") is None else str(ckpt_row.get("epoch_failed"))
        if r.get("error_type", "") != exp_err or r.get("epoch_failed", "") != exp_ep:
            raise AuditError(
                f"post-seal checkpoint corruption for key {d}: failure metadata disagrees with sealed bundle"
            )


def _verify_pkg_shrunk_and_checkpoints(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    work_root: Path | None,
    *,
    t1_a3_manifest_path: Path | None = None,
    fit_pin: object | None = None,
) -> None:
    deps = cast(Mapping[str, object], manifest.get("dependencies", {}))
    shrunk_deps = [
        rec
        for bname in ("own_keys", "twin_keys")
        for rec in cast(Sequence[Mapping[str, object]], deps.get(bname, ()))
        if rec.get("s_level") in {"xs", "xr"}
    ]
    shrunk_by_digest = {str(rec["key_digest"]): rec for rec in shrunk_deps}
    # Opus M2: every xs/xr row must carry a shrunk dependency record even if work_root is omitted.
    has_shrunk_rows = False
    for r in rows:
        if r["owner_tier"] == "closed_form" or r["role"] == "head_only":
            continue
        row_s, _, _ = _expected_fit_keys_for_row(r)
        if row_s in ("xs", "xr"):
            has_shrunk_rows = True
            rec = shrunk_by_digest.get(r["key_digest"])
            if rec is None or rec.get("s_level") != row_s:
                raise AuditError(
                    f"shrunk ({row_s}) row {r['canonical_str']!r} (key {r['key_digest']}) "
                    "missing required shrunk dependency record"
                )
    pending = cast(Mapping[str, Sequence[str]], manifest.get("pending_shrunk_cells", {}))
    if (shrunk_deps or has_shrunk_rows or pending) and work_root is None:
        raise AuditError("auditing a package bundle with shrunk (xs/xr) or pending cells requires work_root")
    t1_key_map: Mapping[str, Mapping[str, object]] | None = None
    if t1_a3_manifest_path is not None and Path(t1_a3_manifest_path).is_file():
        t1_a3 = cast(Mapping[str, object], json.loads(Path(t1_a3_manifest_path).read_text(encoding="utf-8")))
        raw_km = t1_a3.get("t1_key_map")
        if isinstance(raw_km, Mapping):
            t1_key_map = cast(Mapping[str, Mapping[str, object]], raw_km)
    if work_root is None:
        return
    wpath = Path(work_root)
    mc_id = str(manifest["machine_class_id"])
    for cell_lbl, digests in pending.items():
        for d in digests:
            if _checkpoint_is_valid_on_disk(wpath, str(d)):
                raise AuditError(
                    f"pending_shrunk_cells lists existing valid checkpoint {d} for {cell_lbl}"
                )
    rows_by_digest: dict[str, list[Mapping[str, str]]] = {}
    for r in rows:
        rows_by_digest.setdefault(r["key_digest"], []).append(r)
    shrunk_digests = set(shrunk_by_digest)
    tier = str(manifest["tier"])
    checked_rows: set[tuple[str, str, str, str, str, str, str, str]] = set()
    ckpt_cache: dict[str, tuple[Mapping[str, object], Mapping[str, object], dict[str, np.ndarray]]] = {}

    def _get_ckpt(d: str) -> tuple[Mapping[str, object], Mapping[str, object], dict[str, np.ndarray]]:
        if d not in ckpt_cache:
            ckpt_cache[d] = _load_verified_checkpoint(wpath, d)
        return ckpt_cache[d]

    with np.load(bundle_dir / "arrays.npz", allow_pickle=False) as npz:
        for rec in shrunk_deps:
            _verify_one_shrunk_dep(
                wpath,
                rec,
                rows_by_digest,
                npz,
                mc_id=mc_id,
                t1_key_map=t1_key_map,
                manifest=manifest,
                fit_pin=fit_pin,
            )
        for r in rows:
            d = r["key_digest"]
            if r["owner_tier"] == "closed_form" or d in shrunk_digests:
                continue
            r_id = (
                d, r["role"], r["canonical_str"], r["generator"],
                r["regime"], r["seed"], r["sample_size"], r["draw"],
            )
            if r_id in checked_rows:
                continue
            checked_rows.add(r_id)
            _verify_one_work_checkpoint_row(
                wpath,
                r,
                tier,
                npz,
                mc_id=mc_id,
                t1_key_map=t1_key_map,
                ckpt_loader=_get_ckpt,
                manifest=manifest,
                fit_pin=fit_pin,
            )


def _import_lg_readings() -> object:
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    import lg_readings as lgread

    return lgread


def _audit_pair_readings_for_cell_fold(
    cspec: Mapping[str, object],
    c_rows: Sequence[Mapping[str, str]],
    k_row: Mapping[str, str],
    t_row: Mapping[str, str] | None,
    npz: Mapping[str, np.ndarray],
) -> dict[str, object]:
    import lg_readings as lgread

    if not c_rows or k_row["status"] != "ok" or any(r["status"] != "ok" for r in c_rows):
        return {"status": _V_FAILED_FIT}
    levels = cast(Mapping[str, str], cspec["levels"])
    bsize = int(cast(int, cspec["sample_size"]))
    y = np.asarray(npz[_pkg_array_key(k_row, "y_test")], dtype=np.float64)
    pk = np.asarray(npz[_pkg_array_key(k_row, "pred_raw")], dtype=np.float64)
    arm5: lgread.Arm5TwinInput | None = None
    if t_row is not None and t_row["status"] == "ok":
        pt = np.asarray(npz[_pkg_array_key(t_row, "pred_raw")], dtype=np.float64)
        arm5 = lgread.Arm5TwinInput(
            canonical=t_row["canonical_str"],
            pred=pt,
            sample_size=int(t_row["sample_size"]),
            fold_sha256=t_row["fold_sha256"],
            heldout_sha256=t_row["heldout_sha256"],
            pred_sha256=lgread.array_sha256(pt),
        )
    ties: list[lgread.TieReading] = []
    combs: list[lgread.Comb50Reading] = []
    encs: list[lgread.EncReading] = []
    twin_encs: list[lgread.EncReading] = []
    try:
        for r in c_rows:
            pc = np.asarray(npz[_pkg_array_key(r, "pred_raw")], dtype=np.float64)
            cand = lgread.CandidateForecastInput(
                levels=levels,
                y_test=y,
                pred_cell=pc,
                pred_control=pk,
                sample_size=bsize,
                fold_sha256=r["fold_sha256"],
                heldout_sha256=r["heldout_sha256"],
            )
            ties.append(lgread.compute_tie_reading(y, pc, pk))
            combs.append(lgread.compute_comb50_for_cell(cand, arm5_twin=arm5))
            encs.append(lgread.compute_enc_reading(y, pc, pk))
            if arm5 is not None:
                twin_encs.append(lgread.compute_twin_enc_for_cell(cand, arm5))
    except ValueError as exc:
        raise AuditError(f"Arm 5 twin authentication failed: {exc}") from exc
    if len(c_rows) == 1:
        out: dict[str, object] = {
            "tie": asdict(ties[0]),
            "comb50": asdict(combs[0]),
            "enc": asdict(encs[0]),
        }
        if twin_encs:
            out["twin_enc"] = asdict(twin_encs[0])
        return out
    out = {
        "tie": asdict(lgread.aggregate_tie_draws(ties)),
        "comb50": asdict(lgread.aggregate_comb50_draws(combs)),
        "enc": asdict(lgread.aggregate_enc_draws(encs)),
    }
    if twin_encs:
        out["twin_enc"] = asdict(lgread.aggregate_enc_draws(twin_encs))
    return out


def _assert_reading_dict_close(
    actual: Mapping[str, object],
    expected: Mapping[str, object],
    label: str,
    *,
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
) -> None:
    if set(actual) != set(expected):
        raise AuditError(f"readings_summary keys mismatch at {label}: {sorted(actual)} != {sorted(expected)}")
    for k, exp_v in expected.items():
        act_v = actual[k]
        if isinstance(exp_v, Mapping):
            if not isinstance(act_v, Mapping):
                raise AuditError(f"readings_summary type mismatch at {label}.{k}")
            _assert_reading_dict_close(act_v, exp_v, f"{label}.{k}", rel_tol=rel_tol, abs_tol=abs_tol)
        elif isinstance(exp_v, list):
            if act_v != exp_v:
                raise AuditError(f"readings_summary list mismatch at {label}.{k}: {act_v!r} != {exp_v!r}")
        elif isinstance(exp_v, bool) or exp_v is None or isinstance(exp_v, str):
            if act_v != exp_v:
                raise AuditError(f"readings_summary mismatch at {label}.{k}: {act_v!r} != {exp_v!r}")
        elif isinstance(exp_v, (int, float)) and (
            isinstance(act_v, bool)
            or not isinstance(act_v, (int, float))
            or not math.isclose(float(act_v), float(exp_v), rel_tol=rel_tol, abs_tol=abs_tol)
        ):
            raise AuditError(f"readings_summary numeric mismatch at {label}.{k}: {act_v!r} != {exp_v!r}")


def _verify_one_cell_pair_readings(
    cspec: Mapping[str, object],
    pub_seeds: tuple[int, ...],
    by_key: Mapping[tuple[str, str, str, str, int, int], Sequence[Mapping[str, str]]],
    saved_pr: Mapping[str, Mapping[str, Mapping[str, Mapping[str, object]]]],
    npz: Mapping[str, np.ndarray],
) -> None:
    cstr = str(cspec["canonical_str"])
    bsize = int(cast(int, cspec["sample_size"]))
    prim_map = cast(Mapping[str, str], cspec["primary_control_by_gen"])
    twin_cstr = cast(str | None, cspec["twin_canonical_str"])
    for gen in cast(Sequence[str], cspec["applicable_generators"]):
        ctrl_cstr = prim_map[gen]
        for reg in _REGIMES:
            for s in pub_seeds:
                c_rows = by_key.get(("cell", cstr, gen, reg, s, bsize), ())
                k_rows = by_key.get(("primary_control", ctrl_cstr, gen, reg, s, bsize), ())
                if not (c_rows and k_rows):
                    if str(s) in saved_pr.get(cstr, {}).get(gen, {}).get(reg, {}):
                        raise AuditError(
                            f"unexpected pair_readings entry at {cstr}.{gen}.{reg}.{s} without cell+control rows"
                        )
                    continue
                t_rows = (
                    by_key.get(("twin", twin_cstr, gen, reg, s, bsize), ())
                    if twin_cstr is not None
                    else ()
                )
                expected_rec = _audit_pair_readings_for_cell_fold(
                    cspec, c_rows, k_rows[0], t_rows[0] if t_rows else None, npz
                )
                try:
                    saved_rec = cast(Mapping[str, object], saved_pr[cstr][gen][reg][str(s)])
                except KeyError as exc:
                    raise AuditError(f"missing pair_readings entry at {cstr}.{gen}.{reg}.{s}") from exc
                _assert_reading_dict_close(saved_rec, expected_rec, f"{cstr}.{gen}.{reg}.{s}")


def _verify_pkg_work_readings(
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    summary: Mapping[str, object],
    npz: Mapping[str, np.ndarray],
    work_root: Path,
) -> None:
    deps = cast(Mapping[str, object], manifest.get("dependencies", {}))
    shrunk_base: dict[str, str] = {}
    xs_recs: list[Mapping[str, object]] = []
    for bname in ("own_keys", "twin_keys"):
        for rec in cast(Sequence[Mapping[str, object]], deps.get(bname, ())):
            if rec.get("s_level") in {"xs", "xr"} and rec.get("base_key_digest"):
                shrunk_base[str(rec["key_digest"])] = str(rec["base_key_digest"])
            if rec.get("s_level") == "xs":
                xs_recs.append(rec)

    expected_attn: dict[str, dict[str, object]] = {}
    expected_cf: dict[str, dict[str, object]] = {}
    for r in rows:
        if r["role"] != "cell":
            continue
        d_attn = r["key_digest"]
        if d_attn not in expected_attn:
            rpath = work_root / "checkpoints" / d_attn[:2] / d_attn / "readings.json"
            if rpath.is_file():
                rec = cast(Mapping[str, object], json.loads(rpath.read_text(encoding="utf-8")))
                ap = rec.get("diag_attn_perm")
                if isinstance(ap, Mapping):
                    expected_attn[d_attn] = {
                        "cell": r["cell"],
                        "generator": r["generator"],
                        "regime": r["regime"],
                        "seed": int(r["seed"]),
                        "status": ap.get("status"),
                        "mse_change": ap.get("mse_change"),
                        "n_eligible_groups": ap.get("n_eligible_groups"),
                        "n_eligible_edges": ap.get("n_eligible_edges"),
                    }
        d_cf = shrunk_base.get(r["key_digest"], r["key_digest"])
        if d_cf not in expected_cf:
            rpath = work_root / "checkpoints" / d_cf[:2] / d_cf / "readings.json"
            if rpath.is_file():
                rec = cast(Mapping[str, object], json.loads(rpath.read_text(encoding="utf-8")))
                cf_map = rec.get("cf")
                if isinstance(cf_map, Mapping) and cf_map:
                    expected_cf[d_cf] = {
                        "cell": r["cell"],
                        "generator": r["generator"],
                        "regime": r["regime"],
                        "seed": int(r["seed"]),
                        "cf": dict(cf_map),
                    }

    if expected_attn or "diag_attn_perm" in summary:
        actual_attn = summary.get("diag_attn_perm")
        if not isinstance(actual_attn, Mapping):
            raise AuditError("readings_summary missing or malformed diag_attn_perm")
        _assert_reading_dict_close(actual_attn, expected_attn, "diag_attn_perm")

    if expected_cf or "cf.ridge" in summary:
        actual_cf = summary.get("cf.ridge")
        if not isinstance(actual_cf, Mapping):
            raise AuditError("readings_summary missing or malformed cf.ridge")
        _assert_reading_dict_close(actual_cf, expected_cf, "cf.ridge")

    row_by_digest = {r["key_digest"]: r for r in rows}
    expected_xr: dict[str, dict[str, object]] = {}
    for rec in xs_recs:
        digest = str(rec["key_digest"])
        base_d = str(rec.get("base_key_digest", ""))
        inners = tuple(str(d) for d in cast(Sequence[str], rec.get("inner_key_digests", ())))
        r = row_by_digest.get(digest)
        if r is None or not base_d or len(inners) != _XFIT_FOLDS:
            continue
        xr_comp = _recompute_shrunk_pred_with_c(work_root, base_d, inners, "xr")
        if xr_comp is None:
            _, base_row, _ = _load_verified_checkpoint(work_root, base_d)
            st = str(base_row.get("status", "failed_error"))
            expected_xr[digest] = {
                "cell": r["cell"],
                "role": r["role"],
                "generator": r["generator"],
                "regime": r["regime"],
                "seed": int(r["seed"]),
                "sample_size": int(r["sample_size"]),
                "status": st,
                "diag_c_raw": None,
                "diag_c": None,
                "mse_raw": None,
                "ratio": None,
                "share": None,
                "base_key_digest": base_d,
                "inner_key_digests": list(inners),
            }
            continue
        c_raw, c_val, pred_xr = xr_comp
        y_arr = np.asarray(npz[_pkg_array_key(r, "y_test")], dtype=np.float64)
        ols_arr = np.asarray(npz[_pkg_array_key(r, "pred_ols_start")], dtype=np.float64)
        ora_arr = np.asarray(npz[_pkg_array_key(r, "pred_oracle")], dtype=np.float64)
        mse_raw = _mse(pred_xr, y_arr)
        mse_ols = _mse(ols_arr, y_arr)
        mse_ora = _mse(ora_arr, y_arr)
        share = None if r["regime"] == "noise" else _recoverable_share(mse_ols, mse_raw, mse_ora)
        expected_xr[digest] = {
            "cell": r["cell"],
            "role": r["role"],
            "generator": r["generator"],
            "regime": r["regime"],
            "seed": int(r["seed"]),
            "sample_size": int(r["sample_size"]),
            "status": "ok",
            "diag_c_raw": c_raw,
            "diag_c": c_val,
            "mse_raw": mse_raw,
            "ratio": mse_raw / mse_ols,
            "share": share,
            "base_key_digest": base_d,
            "inner_key_digests": list(inners),
        }

    if expected_xr or "H24.xr" in summary:
        actual_xr = summary.get("H24.xr")
        if not isinstance(actual_xr, Mapping):
            raise AuditError("readings_summary missing or malformed H24.xr")
        _assert_reading_dict_close(actual_xr, expected_xr, "H24.xr", rel_tol=1e-5, abs_tol=1e-5)


def _verify_pkg_linear_readings(
    rows: Sequence[Mapping[str, str]],
    folds_by_id: Mapping[tuple[str, str, int, int], dict[str, str]],
    summary: Mapping[str, object],
    npz: Mapping[str, np.ndarray],
) -> None:
    lin_keys = ("R1", "L.par", "L.rand", "L.all")
    if not any(k in summary for k in lin_keys):
        return
    import lg_readings as lgread
    import lg_registry as lgr

    lin_inputs = summary.get("linear_audit_inputs")
    if not isinstance(lin_inputs, Mapping):
        raise AuditError("readings_summary with R1/L.* missing required linear_audit_inputs")
    row_by_fid: dict[tuple[str, str, int, int], Mapping[str, str]] = {}
    for r in rows:
        fid = (r["generator"], r["regime"], int(r["seed"]), int(r["sample_size"]))
        row_by_fid.setdefault(fid, r)

    b109_fids = sorted(fid for fid in folds_by_id if fid[3] == _PROD_N_TRAIN)
    exp_r1: dict[str, dict[str, object]] = {}
    exp_lall: dict[str, dict[str, object]] = {}
    exp_lrand: dict[str, dict[str, object]] = {}
    exp_lpar: dict[str, dict[str, object]] = {}
    arr_names = set(npz.files) if hasattr(npz, "files") else set(npz)

    for gen, reg, seed, bsize in b109_fids:
        fkey = f"{gen}__{reg}__seed{seed}__b{bsize}"
        req_arrs = tuple(f"fold_lin__{fkey}__{s}" for s in ("x_train", "x_test", "f_train", "f_test", "y_train"))
        if not all(k in arr_names for k in req_arrs):
            raise AuditError(f"linear readings audit missing fold_lin arrays for {fkey}")
        sample_row = row_by_fid.get((gen, reg, seed, bsize))
        if sample_row is None:
            raise AuditError(f"linear readings audit missing bundle row for fold {fkey}")
        x_tr = np.asarray(npz[req_arrs[0]], dtype=np.float32)
        x_te = np.asarray(npz[req_arrs[1]], dtype=np.float32)
        f_tr = np.asarray(npz[req_arrs[2]], dtype=np.float32)
        f_te = np.asarray(npz[req_arrs[3]], dtype=np.float32)
        y_tr = np.asarray(npz[req_arrs[4]], dtype=np.float64)
        y_te = np.asarray(npz[_pkg_array_key(sample_row, "y_test")], dtype=np.float64)
        ols_te = np.asarray(npz[_pkg_array_key(sample_row, "pred_ols_start")], dtype=np.float64)
        ora_te = np.asarray(npz[_pkg_array_key(sample_row, "pred_oracle")], dtype=np.float64)

        fold_meta = folds_by_id[(gen, reg, seed, bsize)]
        if lgread.heldout_digest(x_te, y_te) != fold_meta["heldout_sha256"]:
            raise AuditError(f"fold_lin x_test/y_test disagrees with heldout_sha256 on {fkey}")
        mu = float(np.mean(y_tr, dtype=np.float64))
        aug_tr = np.column_stack([np.asarray(f_tr, dtype=np.float64), np.ones(len(y_tr), dtype=np.float64)])
        coef = np.linalg.lstsq(aug_tr, y_tr - mu, rcond=None)[0]
        ols_check = mu + np.asarray(f_te, dtype=np.float64) @ coef[:-1] + coef[-1]
        if not np.allclose(ols_check, ols_te, atol=1e-4, rtol=1e-4):
            raise AuditError(f"fold_lin f_train/y_train/f_test disagrees with pred_ols_start on {fkey}")

        inp = lin_inputs.get(fkey)
        if not isinstance(inp, Mapping):
            raise AuditError(f"linear_audit_inputs missing entry for {fkey}")
        lfa = lgread.LinearFoldArrays(
            x_train=x_tr,
            x_test=x_te,
            f_train=f_tr,
            f_test=f_te,
            y_train=y_tr,
            y_test=y_te,
            pred_oracle=ora_te,
            regime=reg,
        )
        r1_nbrs = [int(n) for n in cast(Sequence[int], inp["r1_neighbors"])]
        r1_in_nbrs = [[int(n) for n in ns] for ns in cast(Sequence[Sequence[int]], inp["r1_inner_neighbors"])]
        r1_row = lgread.fit_linear_par_row(lfa, r1_nbrs, row_name="R1", inner_neighbors=r1_in_nbrs)
        exp_r1[fkey] = {
            "status": "ok",
            "mse_raw": r1_row.mse,
            "ratio": r1_row.ratio_vs_ols,
            "share": r1_row.share,
            "diag_c": r1_row.c,
        }
        all_row = lgread.fit_linear_all_row(lfa)
        exp_lall[fkey] = {
            "mse": all_row.mse,
            "ratio_vs_ols": all_row.ratio_vs_ols,
            "share": all_row.share,
            "c": all_row.c,
        }
        draw_sets = [[int(n) for n in ds] for ds in cast(Sequence[Sequence[int]], inp["lrand_draw_sets"])]
        rand_row = lgread.fit_linear_rand_row(lfa, draw_sets, row_name="L.rand")
        exp_lrand[fkey] = {
            "mse": rand_row.mse,
            "ratio_vs_ols": rand_row.ratio_vs_ols,
            "share": rand_row.share,
        }
        lpar_nbrs = cast(Mapping[str, Sequence[int]], inp["lpar_neighbors"])
        lpar_in_nbrs = cast(Mapping[str, Sequence[Sequence[int]]], inp["lpar_inner_neighbors"])
        per_g: dict[str, dict[str, object]] = {}
        for g_val in ("c", "q", "m", "true", "k2", "k3"):
            if lgr.edge_token(gen, reg, g_val, b2=False) is None:
                continue
            nbrs = [int(n) for n in lpar_nbrs[g_val]]
            if g_val == "true":
                prow = lgread.fit_linear_par_row(lfa, nbrs, row_name="L.par.true")
            else:
                in_ns = [[int(n) for n in ns] for ns in lpar_in_nbrs[g_val]]
                prow = lgread.fit_linear_par_row(lfa, nbrs, row_name=f"L.par.{g_val}", inner_neighbors=in_ns)
            per_g[g_val] = {
                "mse": prow.mse,
                "ratio_vs_ols": prow.ratio_vs_ols,
                "share": prow.share,
                "c": prow.c,
            }
        exp_lpar[fkey] = per_g

    for name, expected_map, tol in (
        ("R1", exp_r1, 1e-4),
        ("L.all", exp_lall, 1e-6),
        ("L.rand", exp_lrand, 1e-6),
        ("L.par", exp_lpar, 1e-6),
    ):
        actual_map = summary.get(name)
        if not isinstance(actual_map, Mapping):
            raise AuditError(f"readings_summary missing or malformed {name}")
        _assert_reading_dict_close(actual_map, expected_map, name, rel_tol=tol, abs_tol=tol)


def _verify_pkg_pair_readings(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    *,
    folds_by_id: Mapping[tuple[str, str, int, int], dict[str, str]] | None = None,
    work_root: Path | None = None,
) -> None:
    has_readings = "readings_summary" in manifest or (bundle_dir / "readings.json").is_file()
    if not has_readings:
        return
    summary = manifest.get("readings_summary")
    if not isinstance(summary, Mapping) or not isinstance(summary.get("pair_readings"), Mapping):
        raise AuditError("readings_summary present but missing required pair_readings mapping")
    _import_lg_readings()
    saved_pr = cast(Mapping[str, Mapping[str, Mapping[str, Mapping[str, object]]]], summary["pair_readings"])
    expected_cells = {str(c["canonical_str"]) for c in cast(Sequence[Mapping[str, object]], manifest["cells"])}
    if set(saved_pr) != expected_cells:
        raise AuditError(
            f"pair_readings cell set disagrees with manifest cells: {sorted(saved_pr)} != {sorted(expected_cells)}"
        )
    by_key: dict[tuple[str, str, str, str, int, int], list[Mapping[str, str]]] = {}
    for r in rows:
        k = (r["role"], r["cell"], r["generator"], r["regime"], int(r["seed"]), int(r["sample_size"]))
        by_key.setdefault(k, []).append(r)
    pub_seeds = tuple(int(s) for s in cast(Sequence[int], manifest["published_seeds"]))
    with np.load(bundle_dir / "arrays.npz", allow_pickle=False) as npz:
        for cspec in cast(Sequence[Mapping[str, object]], manifest["cells"]):
            _verify_one_cell_pair_readings(cspec, pub_seeds, by_key, saved_pr, npz)
        if work_root is not None:
            _verify_pkg_work_readings(manifest, rows, summary, npz, Path(work_root))
        if folds_by_id is not None:
            _verify_pkg_linear_readings(rows, folds_by_id, summary, npz)


def _merge_pkgj_sealed_pkgh_rows(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    prior_bundle_dirs: Mapping[str, Path] | None,
) -> tuple[list[Mapping[str, str]], dict[str, np.ndarray]]:
    tier = str(manifest["tier"])
    pub_seeds = {int(s) for s in cast(Sequence[int], manifest["published_seeds"])}
    combined_rows: list[Mapping[str, str]] = list(rows)
    with np.load(bundle_dir / "arrays.npz", allow_pickle=False) as npz:
        combined_arrays: dict[str, np.ndarray] = {k: np.asarray(npz[k]) for k in npz.files}
    if tier == "PkgJ" and prior_bundle_dirs and "PkgH" in prior_bundle_dirs:
        h_dir = Path(prior_bundle_dirs["PkgH"])
        h_man = cast(Mapping[str, object], json.loads((h_dir / "manifest.json").read_text(encoding="utf-8")))
        h_pub_seeds = {int(s) for s in cast(Sequence[int], h_man.get("published_seeds", ()))}
        combined_rows = [
            r
            for r in combined_rows
            if not (r["owner_tier"] in {"PkgH", "PkgH-B"} and int(r["seed"]) not in h_pub_seeds)
        ]
        with (h_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
            combined_rows.extend(r for r in csv.DictReader(fh) if int(r["seed"]) in (pub_seeds & h_pub_seeds))
        with np.load(h_dir / "arrays.npz", allow_pickle=False) as h_npz:
            for k in h_npz.files:
                combined_arrays.setdefault(k, np.asarray(h_npz[k]))
    return combined_rows, combined_arrays


def _build_audit_effect_inputs(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    prior_bundle_dirs: Mapping[str, Path] | None,
) -> tuple[list[object], set[tuple[str, int]], object]:
    _import_lg_readings()
    import lg_readings as lgread

    combined_rows, combined_arrays = _merge_pkgj_sealed_pkgh_rows(
        bundle_dir, manifest, rows, prior_bundle_dirs
    )
    grouped: dict[tuple[str, str, str, int, int], list[Mapping[str, str]]] = {}
    y_by_fold: dict[tuple[str, str, int, int], np.ndarray] = {}
    seen: set[tuple[str, str, str, int, int, int, str]] = set()
    for r in combined_rows:
        if r["role"] not in {"cell", "primary_control", "matched_v1", "p11", "twin"}:
            continue
        bsize, seed, draw = int(r["sample_size"]), int(r["seed"]), int(r["draw"])
        base_cstr = r["canonical_str"].split("@", 1)[0]
        rk = (base_cstr, r["generator"], r["regime"], seed, bsize, draw, r["key_digest"])
        if rk in seen:
            continue
        seen.add(rk)
        grouped.setdefault((base_cstr, r["generator"], r["regime"], seed, bsize), []).append(r)
        fk = (r["generator"], r["regime"], seed, bsize)
        if fk not in y_by_fold:
            y_by_fold[fk] = np.asarray(combined_arrays[_pkg_array_key(r, "y_test")], dtype=np.float64)

    outcomes: list[object] = []
    present: set[tuple[str, int]] = set()
    pred_map: dict[tuple[str, str, str, int, int], np.ndarray] = {}
    pred_by_draw: dict[tuple[str, str, str, int, int, int], np.ndarray] = {}
    for (cstr, gen, reg, seed, bsize), drows in sorted(grouped.items()):
        present.add((cstr, bsize))
        n_obs = len(drows)
        ok_preds: list[np.ndarray] = []
        for r in sorted(drows, key=lambda item: int(item["draw"])):
            draw = int(r["draw"])
            is_ok = r["status"] == "ok"
            if is_ok:
                arr = np.asarray(combined_arrays[_pkg_array_key(r, "pred_raw")], dtype=np.float64)
                pred_by_draw[(cstr, gen, reg, seed, bsize, draw)] = arr
                ok_preds.append(arr)
            outcomes.append(
                lgread.SeedOutcome(
                    cell=cstr,
                    generator=gen,
                    regime=reg,
                    seed=seed,
                    fold_sha256=r["fold_sha256"],
                    status="ok" if is_ok else _V_FAILED_FIT,
                    mse=float(r["mse_raw"]) if is_ok else None,
                    ratio=float(r["ratio"]) if is_ok else None,
                    share=float(r["share"]) if (is_ok and r["share"] != "") else None,
                    heldout_sha256=r["heldout_sha256"],
                    sample_size=bsize,
                    draw=draw,
                    n_draws_observed=n_obs,
                )
            )
        if len(ok_preds) == n_obs:
            pred_map[(cstr, gen, reg, seed, bsize)] = (
                ok_preds[0] if n_obs == 1 else np.mean(ok_preds, axis=0)
            )
    return outcomes, present, lgread.EffectForecasts(y_by_fold, pred_map, pred_by_draw)


def _reconstruct_published_effect_result(
    spec: object, rec: Mapping[str, object]
) -> object:
    import lg_readings as lgread

    summary = lgread.PairedSummary(
        k=int(cast(int, rec["n_seeds"])),
        mean=None if rec.get("mean") is None else float(cast(float, rec["mean"])),
        sd=None if rec.get("sd") is None else float(cast(float, rec["sd"])),
        se=None if rec.get("se") is None else float(cast(float, rec["se"])),
        ci_low=None if rec.get("ci_low") is None else float(cast(float, rec["ci_low"])),
        ci_high=None if rec.get("ci_high") is None else float(cast(float, rec["ci_high"])),
        n_positive=int(cast(int, rec.get("n_positive", 0))),
        status=str(rec["status"]),
    )
    raw_ties = cast(Sequence[Mapping[str, object]], rec.get("tie_readings", ()))
    ties = tuple(
        lgread.TieReading(
            n_total=int(cast(int, tr["n_total"])),
            n_tied=int(cast(int, tr["n_tied"])),
            n_diff=int(cast(int, tr["n_diff"])),
            mse_cell_all=float(cast(float, tr["mse_cell_all"])),
            mse_comparator_all=float(cast(float, tr["mse_comparator_all"])),
            delta_all=float(cast(float, tr["delta_all"])),
            delta_diff=None if tr.get("delta_diff") is None else float(cast(float, tr["delta_diff"])),
            status=str(tr["status"]),
        )
        for tr in raw_ties
    )
    return lgread.EffectResult(
        spec=cast(lgread.EffectSpec, spec),
        summary=summary,
        n_failed_seeds=int(cast(int, rec.get("n_failed_seeds", 0))),
        seeds_observed=tuple(int(s) for s in cast(Sequence[int], rec.get("seeds_observed", ()))),
        tie_status=str(rec["tie_status"]),
        pairing_label=str(rec["pairing"]),
        tie_readings=ties,
    )


def _verify_pkg_effects(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    prior_bundle_dirs: Mapping[str, Path] | None,
) -> None:
    _import_lg_readings()
    import lg_readings as lgread

    eff_path = bundle_dir / "effects.json"
    if not eff_path.is_file():
        raise AuditError(f"missing effects.json in {bundle_dir}")
    frozen_effects = cast(Sequence[lgread.EffectSpec], _frozen_a4_effects())
    expected_eff_sha = lgread.effects_sha256(frozen_effects)
    if (
        manifest.get("effects_sha256") != expected_eff_sha
        or hashlib.sha256(eff_path.read_bytes()).hexdigest() != expected_eff_sha
    ):
        raise AuditError("effects.json or manifest effects_sha256 disagrees with frozen A4 effects")
    eff_summary = manifest.get("effects_summary")
    if not isinstance(eff_summary, Mapping):
        raise AuditError("package manifest missing effects_summary")
    tier = str(manifest["tier"])
    if eff_summary.get("package") != tier:
        raise AuditError(f"effects_summary package {eff_summary.get('package')!r} != {tier!r}")
    outcomes, present, forecasts = _build_audit_effect_inputs(bundle_dir, manifest, rows, prior_bundle_dirs)
    pkg_effects = [e for e in frozen_effects if e.package == tier]
    expected_ids = {
        e.effect_id
        for e in pkg_effects
        if (e.cell_a_canonical, e.cell_a_sample_size) in present
        and (e.cell_b_canonical, e.cell_b_sample_size) in present
    }
    evaluated = cast(Mapping[str, Mapping[str, object]], eff_summary.get("evaluated", {}))
    if set(evaluated) != expected_ids:
        raise AuditError(
            f"effects_summary evaluated IDs disagree with applicable {tier} effects "
            f"(missing={len(expected_ids - set(evaluated))}, extra={len(set(evaluated) - expected_ids)})"
        )
    pub_seeds = {int(s) for s in cast(Sequence[int], manifest["published_seeds"])}
    h_sealed = _load_pkgh_sealed_seeds(manifest, prior_bundle_dirs)
    use_mask = h_sealed is not None and not pub_seeds.issubset(h_sealed)
    all_outcomes = cast(Sequence[lgread.SeedOutcome], outcomes)
    masked_outcomes = [o for o in all_outcomes if h_sealed is not None and o.seed in h_sealed] if use_mask else all_outcomes
    by_id = {e.effect_id: e for e in pkg_effects}
    for eid, rec in evaluated.items():
        try:
            pub_res = _reconstruct_published_effect_result(by_id[eid], rec)
            eff_outcomes = masked_outcomes if (use_mask and _audit_effect_depends_on_pkgh(by_id[eid])) else all_outcomes
            lgread.audit_effect_result(
                cast(lgread.EffectResult, pub_res),
                eff_outcomes,
                forecasts=cast(lgread.EffectForecasts, forecasts),
                frozen_effects=frozen_effects,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AuditError(f"effect audit failed for {eid!r}: {exc}") from exc


def audit_package_coverage(pkgh_bundle_dir: Path, pkgj_bundle_dir: Path) -> None:
    """Verify A4 rev 4 effective coverage across sealed PkgH & PkgJ bundles via ``verify_a4_coverage``."""
    _import_lg_readings()
    import lg_readings as lgread

    package_cells: dict[tuple[str, int], Mapping[str, str]] = {}
    cell_sample_rows: list[dict[str, object]] = []
    eff_sample_rows: list[dict[str, object]] = []
    for bdir in (Path(pkgh_bundle_dir), Path(pkgj_bundle_dir)):
        man = cast(Mapping[str, object], json.loads((bdir / "manifest.json").read_text(encoding="utf-8")))
        for cspec in cast(Sequence[Mapping[str, object]], man.get("cells", ())):
            cstr = str(cspec["canonical_str"])
            bsize = int(cast(int, cspec["sample_size"]))
            lv = cast(Mapping[str, str], cspec["levels"])
            package_cells[(cstr, bsize)] = lv
            cell_sample_rows.append(
                {
                    "canonical_str": cstr,
                    "head_only_mse": True if cspec.get("head_only_cell") else None,
                    "oracle_mse": True,
                    "H24.xs": True if lv.get("S") == "xs" else None,
                    "H24.xr": True if lv.get("S") == "xr" else None,
                }
            )
        rs = cast(Mapping[str, object], man.get("readings_summary", {}))
        if isinstance(rs.get("pair_readings"), Mapping) and rs["pair_readings"]:
            cell_sample_rows.append({"tie": True, "comb50": True, "comb50.arm5": True, "enc": True})
        if isinstance(rs.get("diag_attn_perm"), Mapping) and rs["diag_attn_perm"]:
            cell_sample_rows.append({"diag_attn_perm": True})
        cell_sample_rows.extend(
            {opt_field: True}
            for opt_field in ("cf.ridge", "H24.xr", "R1", "L.par", "L.rand", "L.all")
            if rs.get(opt_field)
        )
        eff_sum = cast(Mapping[str, object], man.get("effects_summary", {}))
        eff_sample_rows.extend(
            {"tie": rec.get("tie_status")}
            for rec in cast(Mapping[str, Mapping[str, object]], eff_sum.get("evaluated", {})).values()
        )

    eff_path = Path(pkgj_bundle_dir) / "effects.json"
    try:
        effects = lgread.load_and_verify_effects_artifact(
            eff_path, expected_sha256=lgread.effects_sha256(lgread.build_a4_effect_list())
        )
        lgread.verify_a4_coverage(
            package_cells,
            effects,
            lgread.PublicationCoverageSample(cell_rows=cell_sample_rows, effect_rows=eff_sample_rows),
        )
    except (lgread.LeadListError, OSError, ValueError) as exc:
        raise AuditError(f"A4 effective coverage audit failed: {exc}") from exc


def audit_package_bundle(
    bundle_dir: Path,
    *,
    t1_a3_manifest_path: Path | None = None,
    prior_bundle_dirs: Mapping[str, Path] | None = None,
    work_root: Path | None = None,
    allow_incomplete: bool = False,
    fit_revision_manifest: Path | None = None,
    refit_check_receipt: Path | None = None,
) -> AuditReport:
    """Independently verify a published A4 exploratory package bundle."""
    root = Path(bundle_dir)
    manifest = _check_pkg_manifest_and_files(root, allow_incomplete=allow_incomplete)
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    import lg_fitpin as lgfp

    try:
        fit_pin = lgfp.resolve_fit_pin_for_audit(
            manifest,
            work_root=work_root,
            manifest_path=fit_revision_manifest,
            receipt_path=refit_check_receipt,
        )
    except lgfp.FitPinError as exc:
        raise AuditError(str(exc)) from exc
    _verify_pkg_external_citations(
        manifest,
        t1_a3_manifest_path=t1_a3_manifest_path,
        prior_bundle_dirs=prior_bundle_dirs,
        work_root=work_root,
    )
    folds_by_id = _load_and_verify_pkg_folds(root, manifest)
    _verify_pkg_twin_specs(cast(Sequence[Mapping[str, object]], manifest["cells"]))
    h_sealed_seeds = _load_pkgh_sealed_seeds(manifest, prior_bundle_dirs)
    rows = _verify_pkg_rows_and_arrays(
        root, manifest, folds_by_id, pkgh_sealed_seeds=h_sealed_seeds
    )
    _audit_verify_pkg_dependencies(manifest, rows)
    _verify_pkg_shrunk_and_checkpoints(
        root,
        manifest,
        rows,
        work_root,
        t1_a3_manifest_path=t1_a3_manifest_path,
        fit_pin=fit_pin,
    )
    _verify_pkg_pair_readings(root, manifest, rows, folds_by_id=folds_by_id, work_root=work_root)
    _verify_pkg_effects(root, manifest, rows, prior_bundle_dirs)
    verdicts = _recompute_pkg_verdicts(manifest, rows)
    saved_verdicts = cast(dict[str, dict[str, object]], json.loads((root / "verdicts.json").read_text(encoding="utf-8")))
    if verdicts != saved_verdicts or verdicts != manifest.get("verdicts"):
        raise AuditError("recomputed exploratory package verdicts disagree with verdicts.json/manifest.json")
    pub_status = str(manifest["publication_status"])
    if (
        manifest.get("tier") == "PkgJ"
        and pub_status in {"COMPLETE", "DEV_COMPLETE"}
        and prior_bundle_dirs
        and "PkgH" in prior_bundle_dirs
    ):
        h_man = cast(
            Mapping[str, object],
            json.loads((Path(prior_bundle_dirs["PkgH"]) / "manifest.json").read_text(encoding="utf-8")),
        )
        if str(h_man.get("publication_status", "")) in {"COMPLETE", "DEV_COMPLETE"}:
            audit_package_coverage(Path(prior_bundle_dirs["PkgH"]), root)
    return AuditReport(
        bundle_dir=root,
        publication_status=pub_status,
        n_rows=len(rows),
        n_folds=len(folds_by_id),
        verdicts=verdicts,
    )


if __name__ == "__main__":
    raise SystemExit(main())
