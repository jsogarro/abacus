"""Fit-revision pin manifest and refit-check receipt verification for light-graph checkpoints.

Allows publish, audit, and worker resume on a fixed post-fit revision to accept checkpoints
produced at a single pinned fit revision only when backed by a passing bit-identical
refit-check receipt covering >= 50 stratified committed keys on the same work directory.

Top-level imports are strictly stdlib + NumPy so ``lg_audit`` can import verification helpers
without pulling in ``lg_experiment`` or PyTorch.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import TYPE_CHECKING, Any, cast
import uuid

import numpy as np

if TYPE_CHECKING:
    import lg_experiment as lge
    import lg_models as lgm
    import lg_synthetic as lgs

__all__ = (
    "FIT_REVISION_PIN_SCHEMA",
    "MIN_REFIT_CHECK_KEYS",
    "REFIT_CHECK_RECEIPT_SCHEMA",
    "FitPinError",
    "FitRevisionManifest",
    "SampledCheckpoint",
    "VerifiedFitPin",
    "build_fit_revision_manifest",
    "load_fit_revision_manifest",
    "resolve_fit_pin_for_audit",
    "resolve_fit_pin_for_publish",
    "resolve_fit_pin_for_worker",
    "run_refit_check",
    "sample_stratified_keys",
    "verify_audit_checkpoint_provenance",
    "verify_manifest_fit_pin_record",
    "verify_refit_check_receipt",
)

FIT_REVISION_PIN_SCHEMA = "lg-fit-revision-pin-v1"
REFIT_CHECK_RECEIPT_SCHEMA = "lg-refit-check-receipt-v1"
MIN_REFIT_CHECK_KEYS = 50

_HEX2_RE = re.compile(r"^[0-9a-f]{2}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class FitPinError(RuntimeError):
    """Raised when fit-revision manifest or refit-check receipt validation fails."""


@dataclass(frozen=True)
class FitRevisionManifest:
    """Pinned provenance of the single fit revision that produced a work directory's checkpoints."""

    schema_version: str
    machine_class_id: str
    script_hashes: Mapping[str, str]
    t1_registry_sha256: str | None
    a4_registry_sha256: str | None
    checkpoint_count: int
    tiers_present: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "machine_class_id": self.machine_class_id,
            "script_hashes": dict(sorted(self.script_hashes.items())),
            "registry_sha256": {
                "t1": self.t1_registry_sha256,
                "a4": self.a4_registry_sha256,
            },
            "checkpoint_count": self.checkpoint_count,
            "tiers_present": list(self.tiers_present),
        }


@dataclass(frozen=True)
class SampledCheckpoint:
    """One committed checkpoint selected for refit-check verification."""

    key_digest: str
    tier: str
    checkpoint_dir: Path


@dataclass(frozen=True)
class VerifiedFitPin:
    """Authenticated fit-revision pin backed by a verified passing refit-check receipt."""

    manifest: FitRevisionManifest
    manifest_sha256: str
    receipt_sha256: str
    work_root: Path

    def matches_script_hashes(self, candidate: object) -> bool:
        return isinstance(candidate, Mapping) and dict(candidate) == dict(self.manifest.script_hashes)

    def matches_checkpoint_provenance(self, meta: Mapping[str, object]) -> bool:
        if not self.matches_script_hashes(meta.get("script_hashes")):
            return False
        exec_id = meta.get("execution_id")
        if not isinstance(exec_id, Mapping):
            return False
        fit_key = exec_id.get("fit_key")
        if not isinstance(fit_key, Mapping):
            return False
        is_a4 = bool(fit_key.get("registry_fit_key"))
        expected_reg = self.manifest.a4_registry_sha256 if is_a4 else self.manifest.t1_registry_sha256
        return expected_reg is not None and meta.get("registry_sha256") == expected_reg

    def manifest_record(self) -> dict[str, object]:
        return {
            "schema_version": self.manifest.schema_version,
            "manifest_sha256": self.manifest_sha256,
            "receipt_sha256": self.receipt_sha256,
            "machine_class_id": self.manifest.machine_class_id,
            "script_hashes": dict(sorted(self.manifest.script_hashes.items())),
            "registry_sha256": {
                "t1": self.manifest.t1_registry_sha256,
                "a4": self.manifest.a4_registry_sha256,
            },
            "tiers_present": list(self.manifest.tiers_present),
        }


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def _validate_script_hashes_map(raw: object, context: str) -> dict[str, str]:
    if not isinstance(raw, Mapping) or not raw:
        raise FitPinError(f"{context}: script_hashes must be a non-empty mapping")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k or not _is_hex64(v):
            raise FitPinError(f"{context}: invalid script_hashes entry {k!r}: {v!r}")
        out[k] = v
    return out


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    tmp = path.parent / f".tmp-{path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        tmp.write_bytes(raw_bytes)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return raw_bytes


def _iter_committed_checkpoint_dirs(work_root: Path) -> list[Path]:
    ck_root = Path(work_root) / "checkpoints"
    if not ck_root.is_dir():
        return []
    dirs: list[Path] = []
    for shard_dir in sorted(ck_root.iterdir()):
        if shard_dir.name.startswith(".") or not shard_dir.is_dir() or not _HEX2_RE.match(shard_dir.name):
            continue
        for key_dir in sorted(shard_dir.iterdir()):
            if key_dir.name.startswith(".") or not key_dir.is_dir() or not _HEX64_RE.match(key_dir.name):
                continue
            dirs.append(key_dir)
    return dirs


def _read_checkpoint_meta(cdir: Path) -> dict[str, object]:
    for fname in ("meta.json", "row.json", "arrays.npz"):
        if not (cdir / fname).is_file():
            raise FitPinError(f"incomplete checkpoint {cdir}: missing {fname}")
    try:
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FitPinError(f"corrupt meta.json in {cdir}: {exc}") from exc
    if not isinstance(meta, dict):
        raise FitPinError(f"malformed meta.json in {cdir}")
    if meta.get("key_digest") != cdir.name:
        raise FitPinError(f"meta key_digest mismatch in {cdir}")
    return meta


def _infer_checkpoint_tier(fit_key: Mapping[str, object], repeat: int) -> str:
    raw_rfk = fit_key.get("registry_fit_key")
    if isinstance(raw_rfk, str) and raw_rfk:
        import lg_experiment as lge
        import lg_registry as lgr

        parts = json.loads(raw_rfk)
        fk = lgr.FitKey(
            int(parts[0]),
            str(parts[1]),
            str(parts[2]),
            str(parts[3]),
            str(parts[4]),
            str(parts[5]),
            int(parts[6]),
            int(parts[7]),
            repeat=repeat,
        )
        try:
            return lge.tier_key_owner(fk)
        except ValueError:
            return "registry"
    tier = str(fit_key.get("tier", "")).strip()
    if not tier:
        raise FitPinError("checkpoint execution_id.fit_key missing tier and registry_fit_key")
    return tier


def _scan_work_checkpoints(work_root: Path) -> list[tuple[Path, dict[str, object], str, bool]]:
    cdirs = _iter_committed_checkpoint_dirs(work_root)
    if not cdirs:
        raise FitPinError(f"no committed checkpoints found in {work_root}")
    entries: list[tuple[Path, dict[str, object], str, bool]] = []
    for cdir in cdirs:
        meta = _read_checkpoint_meta(cdir)
        exec_id = meta.get("execution_id")
        if not isinstance(exec_id, Mapping) or not isinstance(exec_id.get("fit_key"), Mapping):
            raise FitPinError(f"invalid execution_id in {cdir / 'meta.json'}")
        fit_key = cast(Mapping[str, object], exec_id["fit_key"])
        repeat = int(cast(int, exec_id.get("repeat", 0)))
        is_a4 = bool(fit_key.get("registry_fit_key"))
        tier = _infer_checkpoint_tier(fit_key, repeat)
        entries.append((cdir, meta, tier, is_a4))
    return entries


def build_fit_revision_manifest(
    work_root: Path,
    *,
    out_path: Path | None = None,
) -> tuple[FitRevisionManifest, str]:
    """Read committed checkpoints in ``work_root`` and emit a single-revision pin manifest.

    Refuses if the directory has no committed checkpoints or if checkpoints disagree on
    ``machine_class_id``, ``script_hashes``, T1 ``registry_sha256``, or A4 ``registry_sha256``.
    """
    entries = _scan_work_checkpoints(Path(work_root))
    seen_mc: set[str] = set()
    ref_scripts: dict[str, str] | None = None
    seen_t1_reg: set[str] = set()
    seen_a4_reg: set[str] = set()
    tiers: set[str] = set()

    for cdir, meta, tier, is_a4 in entries:
        mc_val = meta.get("machine_class_id")
        if not _is_hex64(mc_val):
            raise FitPinError(f"invalid machine_class_id in {cdir / 'meta.json'}")
        seen_mc.add(cast(str, mc_val))

        s_hashes = _validate_script_hashes_map(meta.get("script_hashes"), str(cdir / "meta.json"))
        if ref_scripts is None:
            ref_scripts = s_hashes
        elif s_hashes != ref_scripts:
            raise FitPinError(f"mixed script_hashes in {work_root}: {cdir.name} disagrees with other checkpoints")

        reg_val = meta.get("registry_sha256")
        if not _is_hex64(reg_val):
            raise FitPinError(f"invalid registry_sha256 in {cdir / 'meta.json'}")
        if is_a4:
            seen_a4_reg.add(cast(str, reg_val))
        else:
            seen_t1_reg.add(cast(str, reg_val))
        tiers.add(tier)

    if len(seen_mc) != 1:
        raise FitPinError(f"mixed machine_class_id in {work_root}: {sorted(seen_mc)}")
    if len(seen_t1_reg) > 1:
        raise FitPinError(f"mixed T1 registry_sha256 in {work_root}: {sorted(seen_t1_reg)}")
    if len(seen_a4_reg) > 1:
        raise FitPinError(f"mixed A4 registry_sha256 in {work_root}: {sorted(seen_a4_reg)}")

    manifest = FitRevisionManifest(
        schema_version=FIT_REVISION_PIN_SCHEMA,
        machine_class_id=next(iter(seen_mc)),
        script_hashes=dict(sorted(cast(dict[str, str], ref_scripts).items())),
        t1_registry_sha256=next(iter(seen_t1_reg)) if seen_t1_reg else None,
        a4_registry_sha256=next(iter(seen_a4_reg)) if seen_a4_reg else None,
        checkpoint_count=len(entries),
        tiers_present=tuple(sorted(tiers)),
    )
    payload = manifest.to_dict()
    if out_path is not None:
        raw_bytes = _atomic_write_json(Path(out_path), payload)
    else:
        raw_bytes = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return manifest, hashlib.sha256(raw_bytes).hexdigest()


def load_fit_revision_manifest(path: Path) -> tuple[FitRevisionManifest, str]:
    """Load and structurally validate a fit-revision manifest JSON file."""
    mpath = Path(path)
    if not mpath.is_file():
        raise FitPinError(f"missing fit-revision manifest: {mpath}")
    raw_bytes = mpath.read_bytes()
    msha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FitPinError(f"corrupt fit-revision manifest {mpath}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise FitPinError(f"malformed fit-revision manifest {mpath}")
    if data.get("schema_version") != FIT_REVISION_PIN_SCHEMA:
        raise FitPinError(f"unexpected fit-revision manifest schema_version: {data.get('schema_version')!r}")
    mc_id = data.get("machine_class_id")
    if not _is_hex64(mc_id):
        raise FitPinError(f"invalid machine_class_id in {mpath}")
    s_hashes = _validate_script_hashes_map(data.get("script_hashes"), str(mpath))
    reg_map = data.get("registry_sha256")
    if not isinstance(reg_map, Mapping):
        raise FitPinError(f"registry_sha256 in {mpath} must be a mapping with 't1'/'a4'")
    t1_reg = reg_map.get("t1")
    a4_reg = reg_map.get("a4")
    if t1_reg is not None and not _is_hex64(t1_reg):
        raise FitPinError(f"invalid registry_sha256.t1 in {mpath}")
    if a4_reg is not None and not _is_hex64(a4_reg):
        raise FitPinError(f"invalid registry_sha256.a4 in {mpath}")
    if t1_reg is None and a4_reg is None:
        raise FitPinError(f"fit-revision manifest {mpath} must pin at least one registry_sha256")
    ckpt_count = data.get("checkpoint_count")
    if type(ckpt_count) is not int or ckpt_count < 1:
        raise FitPinError(f"invalid checkpoint_count in {mpath}: {ckpt_count!r}")
    raw_tiers = data.get("tiers_present")
    if not isinstance(raw_tiers, list) or not raw_tiers or not all(isinstance(t, str) and t for t in raw_tiers):
        raise FitPinError(f"invalid tiers_present in {mpath}")
    manifest = FitRevisionManifest(
        schema_version=FIT_REVISION_PIN_SCHEMA,
        machine_class_id=cast(str, mc_id),
        script_hashes=s_hashes,
        t1_registry_sha256=cast(str | None, t1_reg),
        a4_registry_sha256=cast(str | None, a4_reg),
        checkpoint_count=ckpt_count,
        tiers_present=tuple(sorted(set(raw_tiers))),
    )
    return manifest, msha


def _allocate_stratified_counts(
    tier_sizes: Mapping[str, int], sample_size: int
) -> dict[str, int]:
    tiers = sorted(tier_sizes)
    if sample_size < len(tiers):
        raise ValueError(
            f"sample_size ({sample_size}) must be at least the number of tiers present ({len(tiers)})"
        )
    total = sum(tier_sizes.values())
    if sample_size > total:
        raise FitPinError(
            f"cannot sample {sample_size} keys from work dir with only {total} committed checkpoints"
        )
    alloc = {t: 1 for t in tiers}
    remaining = sample_size - len(tiers)
    if remaining == 0:
        return alloc
    caps = {t: tier_sizes[t] - 1 for t in tiers}
    total_cap = sum(caps.values())
    exact = {t: (remaining * caps[t]) / total_cap for t in tiers}
    for t in tiers:
        add = min(caps[t], int(exact[t]))
        alloc[t] += add
        remaining -= add
    remainders = sorted(
        tiers,
        key=lambda t: (-(exact[t] - int(exact[t])), t),
    )
    while remaining > 0:
        progressed = False
        for t in remainders:
            if remaining == 0:
                break
            if alloc[t] < tier_sizes[t]:
                alloc[t] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def sample_stratified_keys(
    work_root: Path,
    *,
    sample_size: int = MIN_REFIT_CHECK_KEYS,
    rng_seed: int = 0,
) -> tuple[SampledCheckpoint, ...]:
    """Deterministically sample ``sample_size >= 50`` committed checkpoints stratified across every tier."""
    if type(sample_size) is not int or sample_size < MIN_REFIT_CHECK_KEYS:
        raise ValueError(
            f"sample_size must be an integer >= {MIN_REFIT_CHECK_KEYS}, got {sample_size!r}"
        )
    entries = _scan_work_checkpoints(Path(work_root))
    by_tier: dict[str, list[SampledCheckpoint]] = {}
    for cdir, meta, tier, _ in entries:
        by_tier.setdefault(tier, []).append(
            SampledCheckpoint(key_digest=str(meta["key_digest"]), tier=tier, checkpoint_dir=cdir)
        )
    for tier in by_tier:
        by_tier[tier].sort(key=lambda item: item.key_digest)

    alloc = _allocate_stratified_counts({t: len(v) for t, v in by_tier.items()}, sample_size)
    rng = random.Random(rng_seed)
    picked: list[SampledCheckpoint] = []
    for tier in sorted(by_tier):
        chosen = rng.sample(by_tier[tier], alloc[tier])
        chosen.sort(key=lambda item: item.key_digest)
        picked.extend(chosen)
    return tuple(picked)


def _reconstruct_work_unit(
    meta: Mapping[str, object],
    row: Mapping[str, object],
) -> lge.WorkUnit:
    import d066_synthetic as syn
    import lg_experiment as lge
    import lg_registry as lgr

    exec_id = cast(Mapping[str, object], meta["execution_id"])
    fk = cast(Mapping[str, object], exec_id["fit_key"])
    repeat = int(cast(int, exec_id.get("repeat", 0)))
    fit_cfg_raw = cast(Mapping[str, Any], fk["fit_config"])
    cfg = syn.FitConfig(**fit_cfg_raw)
    n_test = int(cast(int, fk["n_test"]))
    seed = int(cast(int, fk["seed"]))

    raw_rfk = fk.get("registry_fit_key")
    if isinstance(raw_rfk, str) and raw_rfk:
        parts = json.loads(raw_rfk)
        fit_key = lgr.FitKey(
            int(parts[0]),
            str(parts[1]),
            str(parts[2]),
            str(parts[3]),
            str(parts[4]),
            str(parts[5]),
            int(parts[6]),
            int(parts[7]),
            repeat=repeat,
        )
        return lge._bind_unit(lge.work_unit_for_fit_key(fit_key, seed), cfg, n_test)

    kind = str(fk["kind"])
    fk_cell = str(fk["cell"])
    row_cell = row.get("cell")
    if kind != "inner" and repeat > 0 and isinstance(row_cell, str) and row_cell:
        cell = row_cell
        canonical_cell = fk_cell
    else:
        cell = fk_cell
        canonical_cell = "" if kind == "head" else fk_cell
    return lge.WorkUnit(
        tier=str(fk["tier"]),
        seed=seed,
        generator=str(fk["generator"]),
        regime=str(fk["regime"]),
        cell=cell,
        kind=kind,
        cut=str(fk["cut"]),
        inner_split=int(cast(int, fk["inner_split"])),
        repeat=repeat,
        n_train=int(cast(int, fk["n_train"])),
        canonical_cell=canonical_cell,
        n_test=n_test,
        fit_config=cfg,
    )


def _prereq_units_for_derived(
    unit: lge.WorkUnit, spec_by_name: Mapping[str, lgm.CellSpec]
) -> list[lge.WorkUnit]:
    import lg_experiment as lge

    if unit.kind != "derived" or unit.cell in {"R1", "PC3"}:
        return []
    if unit.cell == "MC1":
        return [
            lge.WorkUnit(
                unit.tier,
                unit.seed,
                unit.generator,
                unit.regime,
                "A00",
                "full",
                n_train=unit.n_train,
                n_test=unit.n_test,
                fit_config=unit.fit_config,
            )
        ]
    spec = spec_by_name[unit.cell]
    if spec.base_cell is None:
        return []
    opts = dict(spec.options)
    src_cell = str(opts.get("xfit_source", spec.name))
    n_folds = int(opts.get("xfit_folds", lge.XFIT_FOLDS))
    base_full = lge.WorkUnit(
        unit.tier,
        unit.seed,
        unit.generator,
        unit.regime,
        spec.base_cell,
        "full",
        n_train=unit.n_train,
        n_test=unit.n_test,
        fit_config=unit.fit_config,
    )
    inners = [
        lge.WorkUnit(
            unit.tier,
            unit.seed,
            unit.generator,
            unit.regime,
            src_cell,
            "inner",
            inner_split=k,
            n_train=unit.n_train,
            n_test=unit.n_test,
            fit_config=unit.fit_config,
        )
        for k in range(n_folds)
    ]
    if unit.cut == "full":
        return [base_full, *inners]
    base_cut = lge.WorkUnit(
        unit.tier,
        unit.seed,
        unit.generator,
        unit.regime,
        spec.base_cell,
        "cut",
        cut=unit.cut,
        n_train=unit.n_train,
        n_test=unit.n_test,
        fit_config=unit.fit_config,
    )
    full_gated = lge.WorkUnit(
        unit.tier,
        unit.seed,
        unit.generator,
        unit.regime,
        unit.cell,
        "derived",
        cut="full",
        n_train=unit.n_train,
        n_test=unit.n_test,
        fit_config=unit.fit_config,
    )
    return [base_full, *inners, base_cut, full_gated]


def _compare_refit_result(
    stored_meta: Mapping[str, object],
    stored_row: Mapping[str, object],
    stored_arrays: Mapping[str, np.ndarray],
    live_result: lge.CellResult,
) -> tuple[bool, str | None, list[str]]:
    import lg_experiment as lge

    live_row_bytes, live_arrays = lge._serialize_result(live_result)
    live_row = cast(Mapping[str, object], json.loads(live_row_bytes.decode("utf-8")))

    mismatched_arrays: list[str] = []
    all_names = sorted(set(stored_arrays) | set(live_arrays))
    for name in all_names:
        if name not in stored_arrays or name not in live_arrays:
            mismatched_arrays.append(name)
            continue
        sa = np.ascontiguousarray(stored_arrays[name])
        la = np.ascontiguousarray(live_arrays[name])
        if sa.dtype != la.dtype or sa.shape != la.shape or sa.tobytes() != la.tobytes():
            mismatched_arrays.append(name)

    meta_mismatches: list[str] = []
    if stored_meta.get("status") != live_result.status or stored_row.get("status") != live_result.status:
        meta_mismatches.append("status")
    for field in ("init_sha", "trained_sha", "fold_sha256", "y_test_sha256", "error_type", "epoch_failed"):
        if stored_row.get(field) != live_row.get(field):
            meta_mismatches.append(field)
    if stored_meta.get("fold_sha256") != live_result.fold_sha256:
        meta_mismatches.append("meta.fold_sha256")

    if not mismatched_arrays and not meta_mismatches:
        return True, None, []
    reasons: list[str] = []
    if mismatched_arrays:
        reasons.append(f"array mismatch: {mismatched_arrays}")
    if meta_mismatches:
        reasons.append(f"fit meta mismatch: {meta_mismatches}")
    return False, "; ".join(reasons), mismatched_arrays


def _refit_and_check_one(
    item: SampledCheckpoint,
    manifest: FitRevisionManifest,
    scratch_env: lge._ExecEnv,
) -> dict[str, object]:
    import lg_experiment as lge

    cdir = item.checkpoint_dir
    meta_bytes = (cdir / "meta.json").read_bytes()
    row_bytes = (cdir / "row.json").read_bytes()
    arr_bytes = (cdir / "arrays.npz").read_bytes()
    meta_sha = hashlib.sha256(meta_bytes).hexdigest()
    row_sha = hashlib.sha256(row_bytes).hexdigest()
    arr_sha = hashlib.sha256(arr_bytes).hexdigest()
    stored_meta = cast(dict[str, object], json.loads(meta_bytes.decode("utf-8")))
    stored_row = cast(dict[str, object], json.loads(row_bytes.decode("utf-8")))

    def _fail(reason: str, *, live_res: lge.CellResult | None = None, bad_arrs: list[str] | None = None) -> dict[str, object]:
        return {
            "key_digest": item.key_digest,
            "tier": item.tier,
            "passed": False,
            "reason": reason,
            "stored_meta_sha256": meta_sha,
            "stored_row_sha256": row_sha,
            "stored_arrays_sha256": arr_sha,
            "stored_status": stored_row.get("status"),
            "live_status": None if live_res is None else live_res.status,
            "stored_init_sha": stored_row.get("init_sha"),
            "live_init_sha": None if live_res is None else live_res.init_sha,
            "stored_trained_sha": stored_row.get("trained_sha"),
            "live_trained_sha": None if live_res is None else live_res.trained_sha,
            "arrays_checked": [],
            "mismatched_arrays": [] if bad_arrs is None else bad_arrs,
        }

    # Verify stored checkpoint internal integrity and pinned provenance before refitting.
    if stored_meta.get("row_sha256") != row_sha:
        return _fail("stored checkpoint row_sha256 mismatch")
    if stored_meta.get("arrays_sha256") != arr_sha:
        return _fail("stored checkpoint arrays_sha256 mismatch")
    if stored_meta.get("script_hashes") != dict(manifest.script_hashes):
        return _fail("stored checkpoint script_hashes does not match manifest")
    exec_id = cast(Mapping[str, object], stored_meta["execution_id"])
    is_a4 = bool(cast(Mapping[str, object], exec_id["fit_key"]).get("registry_fit_key"))
    pin_reg = manifest.a4_registry_sha256 if is_a4 else manifest.t1_registry_sha256
    if stored_meta.get("registry_sha256") != pin_reg:
        return _fail("stored checkpoint registry_sha256 does not match manifest")

    unit = _reconstruct_work_unit(stored_meta, stored_row)
    if lge.key_digest(unit, scratch_env.mc_id) != item.key_digest:
        return _fail("reconstructed WorkUnit key_digest does not match stored checkpoint")

    for prereq in _prereq_units_for_derived(unit, scratch_env.spec_by_name):
        action, detail = lge._run_one_unit(scratch_env, prereq)
        if action not in {"executed", "skipped_committed"}:
            return _fail(f"failed to refit prerequisite {prereq.cell}/{prereq.kind}: {action} {detail}")

    fold = lge._get_fold(scratch_env, unit)
    readings_out: dict[str, object] = {}
    live_res = lge._compute_unit_result(scratch_env, unit, fold, readings_out)
    if live_res is None:
        return _fail("live refit returned None (missing prerequisite)")

    with np.load(cdir / "arrays.npz", allow_pickle=False) as npz:
        stored_arrays = {k: npz[k].copy() for k in npz.files}

    passed, reason, bad_arrs = _compare_refit_result(stored_meta, stored_row, stored_arrays, live_res)
    return {
        "key_digest": item.key_digest,
        "tier": item.tier,
        "passed": passed,
        "reason": reason,
        "stored_meta_sha256": meta_sha,
        "stored_row_sha256": row_sha,
        "stored_arrays_sha256": arr_sha,
        "stored_status": stored_row.get("status"),
        "live_status": live_res.status,
        "stored_init_sha": stored_row.get("init_sha"),
        "live_init_sha": live_res.init_sha,
        "stored_trained_sha": stored_row.get("trained_sha"),
        "live_trained_sha": live_res.trained_sha,
        "arrays_checked": sorted(stored_arrays),
        "mismatched_arrays": bad_arrs,
    }


def run_refit_check(
    work_root: Path,
    out_dir: Path,
    *,
    manifest_path: Path | None = None,
    sample_size: int = MIN_REFIT_CHECK_KEYS,
    rng_seed: int = 0,
    registry: Sequence[lgm.CellSpec] | None = None,
    machine_class: lge.MachineClass | None = None,
    fold_cache: Mapping[lge.FoldCacheKey, lgs.GraphFold] | None = None,
) -> tuple[dict[str, object], str]:
    """Sample >= 50 committed keys across every tier, refit with live code, and write a receipt."""
    import lg_experiment as lge
    import lg_models as lgm

    if type(sample_size) is not int or sample_size < MIN_REFIT_CHECK_KEYS:
        raise ValueError(
            f"sample_size must be an integer >= {MIN_REFIT_CHECK_KEYS}, got {sample_size!r}"
        )

    work_path = Path(work_root).resolve()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mc = lge.detect_machine_class() if machine_class is None else machine_class
    mc_id = lge.machine_class_id(mc)
    reg_tuple = tuple(lgm.REGISTRY if registry is None else registry)

    # Always validate single-revision consistency of the work directory.
    scanned_manifest, _ = build_fit_revision_manifest(work_path)
    if manifest_path is None:
        manifest, manifest_sha = build_fit_revision_manifest(
            work_path, out_path=out_path / "fit_revision_manifest.json"
        )
    else:
        manifest, manifest_sha = load_fit_revision_manifest(manifest_path)
        if (
            manifest.machine_class_id != scanned_manifest.machine_class_id
            or dict(manifest.script_hashes) != dict(scanned_manifest.script_hashes)
            or manifest.t1_registry_sha256 != scanned_manifest.t1_registry_sha256
            or manifest.a4_registry_sha256 != scanned_manifest.a4_registry_sha256
        ):
            raise FitPinError(
                f"work_root {work_path} checkpoints do not match fit-revision manifest {manifest_path}"
            )

    if manifest.machine_class_id != mc_id:
        raise FitPinError(
            f"fit-revision manifest machine_class_id {manifest.machine_class_id!r} != host {mc_id!r}"
        )

    sampled = sample_stratified_keys(work_path, sample_size=sample_size, rng_seed=rng_seed)
    reg_sha = lgm.registry_sha256(reg_tuple)
    app_sha = lge.applicability_sha256(lge.build_applicability(reg_tuple))
    a4_reg_sha = lge._a4_registry_sha256(reg_sha, app_sha)
    live_scripts = lge.script_source_hashes()

    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="abacus-refit-check-") as scratch_td:
        scratch_env = lge._ExecEnv(
            work_root=Path(scratch_td),
            mc=mc,
            mc_id=mc_id,
            registry=reg_tuple,
            spec_by_name={s.name: s for s in reg_tuple},
            reg_sha=reg_sha,
            app_sha=app_sha,
            script_hashes=live_scripts,
            fold_cache={} if fold_cache is None else dict(fold_cache),
            inner_fold_cache={},
            after_stage_hook=None,
            a4_reg_sha=a4_reg_sha,
            readings_hook=None,
        )
        for item in sampled:
            results.append(_refit_and_check_one(item, manifest, scratch_env))

    tiers_sampled = sorted({str(r["tier"]) for r in results})
    passed = (
        len(results) >= MIN_REFIT_CHECK_KEYS
        and set(manifest.tiers_present).issubset(set(tiers_sampled))
        and all(bool(r["passed"]) for r in results)
    )
    receipt: dict[str, object] = {
        "schema_version": REFIT_CHECK_RECEIPT_SCHEMA,
        "fit_revision_manifest_sha256": manifest_sha,
        "work_root": str(work_path),
        "machine_class_id": mc_id,
        "rng_seed": int(rng_seed),
        "sample_size": len(results),
        "tiers_present": list(manifest.tiers_present),
        "tiers_sampled": tiers_sampled,
        "live_script_hashes": dict(sorted(live_scripts.items())),
        "live_registry_sha256": {
            "t1": reg_sha,
            "a4": a4_reg_sha,
        },
        "sampled_key_digests": [str(r["key_digest"]) for r in results],
        "results": results,
        "passed": passed,
    }
    raw_bytes = _atomic_write_json(out_path / "refit_check_receipt.json", receipt)
    return receipt, hashlib.sha256(raw_bytes).hexdigest()


def _verify_work_dir_revision_purity(
    work_root: Path,
    pin: VerifiedFitPin,
    live_script_hashes: Mapping[str, str],
    live_t1_reg_sha: str | None,
    live_a4_reg_sha: str | None,
) -> None:
    live_scripts = dict(live_script_hashes)
    for cdir in _iter_committed_checkpoint_dirs(work_root):
        meta = _read_checkpoint_meta(cdir)
        if pin.matches_checkpoint_provenance(meta):
            continue
        exec_id = meta.get("execution_id")
        if not isinstance(exec_id, Mapping) or not isinstance(exec_id.get("fit_key"), Mapping):
            raise FitPinError(f"malformed execution_id in {cdir / 'meta.json'}")
        is_a4 = bool(cast(Mapping[str, object], exec_id["fit_key"]).get("registry_fit_key"))
        live_reg = live_a4_reg_sha if is_a4 else live_t1_reg_sha
        reg_ok = live_reg is None or meta.get("registry_sha256") == live_reg
        if meta.get("script_hashes") == live_scripts and reg_ok:
            continue
        raise FitPinError(
            f"checkpoint {cdir.name} in {work_root} matches neither pinned fit revision nor live code"
        )


def verify_refit_check_receipt(
    manifest_path: Path,
    receipt_path: Path,
    *,
    work_root: Path,
    machine_class_id: str,
    live_script_hashes: Mapping[str, str],
    live_t1_reg_sha: str | None = None,
    live_a4_reg_sha: str | None = None,
) -> VerifiedFitPin:
    """Verify a passing refit-check receipt against its manifest, work_root, and live code."""
    manifest, manifest_sha = load_fit_revision_manifest(manifest_path)
    rpath = Path(receipt_path)
    if not rpath.is_file():
        raise FitPinError(f"missing refit-check receipt: {rpath}")
    raw_bytes = rpath.read_bytes()
    receipt_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FitPinError(f"corrupt refit-check receipt {rpath}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise FitPinError(f"malformed refit-check receipt {rpath}")
    if data.get("schema_version") != REFIT_CHECK_RECEIPT_SCHEMA:
        raise FitPinError(f"unexpected refit-check receipt schema_version: {data.get('schema_version')!r}")
    if data.get("passed") is not True:
        raise FitPinError(f"refit-check receipt {rpath} did not pass (passed={data.get('passed')!r})")
    if data.get("fit_revision_manifest_sha256") != manifest_sha:
        raise FitPinError(
            f"refit-check receipt {rpath} is bound to manifest {data.get('fit_revision_manifest_sha256')!r}, "
            f"not {manifest_sha!r}"
        )
    resolved_work = Path(work_root).resolve()
    raw_work = data.get("work_root")
    if not isinstance(raw_work, str) or not raw_work or Path(raw_work).resolve() != resolved_work:
        raise FitPinError(
            f"refit-check receipt {rpath} is bound to work_root {raw_work!r}, not {str(resolved_work)!r}"
        )
    if manifest.machine_class_id != machine_class_id or data.get("machine_class_id") != machine_class_id:
        raise FitPinError(
            f"fit-revision pin/receipt machine_class_id mismatch against {machine_class_id!r}"
        )
    if data.get("live_script_hashes") != dict(live_script_hashes):
        raise FitPinError("refit-check receipt live_script_hashes do not match live code")

    live_regs = data.get("live_registry_sha256")
    if isinstance(live_regs, Mapping):
        if live_t1_reg_sha is not None and manifest.t1_registry_sha256 is not None:
            if live_regs.get("t1") != live_t1_reg_sha:
                raise FitPinError("refit-check receipt live T1 registry_sha256 does not match live registry")
        if live_a4_reg_sha is not None and manifest.a4_registry_sha256 is not None:
            if live_regs.get("a4") != live_a4_reg_sha:
                raise FitPinError("refit-check receipt live A4 registry_sha256 does not match live registry")

    sampled_keys = data.get("sampled_key_digests")
    results = data.get("results")
    if (
        not isinstance(sampled_keys, list)
        or not isinstance(results, list)
        or len(sampled_keys) < MIN_REFIT_CHECK_KEYS
        or len(results) != len(sampled_keys)
        or data.get("sample_size") != len(sampled_keys)
    ):
        raise FitPinError(
            f"refit-check receipt {rpath} must record at least {MIN_REFIT_CHECK_KEYS} passing sampled keys"
        )
    if len(set(sampled_keys)) != len(sampled_keys) or not all(_is_hex64(k) for k in sampled_keys):
        raise FitPinError(f"refit-check receipt {rpath} has duplicate or invalid sampled_key_digests")

    seen_tiers: set[str] = set()
    result_keys: list[str] = []
    for entry in results:
        if not isinstance(entry, Mapping):
            raise FitPinError(f"malformed result entry in {rpath}")
        kd = entry.get("key_digest")
        if not _is_hex64(kd) or entry.get("passed") is not True or entry.get("mismatched_arrays"):
            raise FitPinError(f"non-passing or malformed key entry {kd!r} in {rpath}")
        result_keys.append(cast(str, kd))
        tier = entry.get("tier")
        if isinstance(tier, str) and tier:
            seen_tiers.add(tier)
        cdir = resolved_work / "checkpoints" / cast(str, kd)[:2] / cast(str, kd)
        for fname, field in (
            ("meta.json", "stored_meta_sha256"),
            ("row.json", "stored_row_sha256"),
            ("arrays.npz", "stored_arrays_sha256"),
        ):
            fpath = cdir / fname
            if not fpath.is_file():
                raise FitPinError(f"sampled checkpoint {kd} missing {fname} in {resolved_work}")
            if hashlib.sha256(fpath.read_bytes()).hexdigest() != entry.get(field):
                raise FitPinError(
                    f"sampled checkpoint {kd} {fname} changed after refit-check receipt was written"
                )
    if result_keys != sampled_keys:
        raise FitPinError(f"refit-check receipt {rpath} results do not match sampled_key_digests")
    if not set(manifest.tiers_present).issubset(seen_tiers):
        missing_tiers = sorted(set(manifest.tiers_present) - seen_tiers)
        raise FitPinError(f"refit-check receipt {rpath} missing required tiers: {missing_tiers}")

    pin = VerifiedFitPin(
        manifest=manifest,
        manifest_sha256=manifest_sha,
        receipt_sha256=receipt_sha,
        work_root=resolved_work,
    )
    _verify_work_dir_revision_purity(
        resolved_work, pin, live_script_hashes, live_t1_reg_sha, live_a4_reg_sha
    )
    return pin


def resolve_fit_pin_for_publish(
    *,
    work_root: Path,
    machine_class_id: str,
    live_script_hashes: Mapping[str, str],
    live_t1_reg_sha: str | None = None,
    live_a4_reg_sha: str | None = None,
    manifest_path: Path | None = None,
    receipt_path: Path | None = None,
    preverified: VerifiedFitPin | None = None,
) -> VerifiedFitPin | None:
    """Resolve optional fit-revision pin for publish/inspection; require both manifest and passing receipt."""
    if preverified is not None:
        return preverified
    if manifest_path is None and receipt_path is None:
        return None
    if manifest_path is None or receipt_path is None:
        raise FitPinError("accepting pinned checkpoints requires both fit_revision_manifest and refit_check_receipt")
    return verify_refit_check_receipt(
        manifest_path,
        receipt_path,
        work_root=work_root,
        machine_class_id=machine_class_id,
        live_script_hashes=live_script_hashes,
        live_t1_reg_sha=live_t1_reg_sha,
        live_a4_reg_sha=live_a4_reg_sha,
    )


def resolve_fit_pin_for_worker(
    *,
    work_root: Path,
    machine_class_id: str,
    live_script_hashes: Mapping[str, str],
    live_t1_reg_sha: str | None = None,
    live_a4_reg_sha: str | None = None,
    manifest_path: Path | None = None,
    receipt_path: Path | None = None,
    preverified: VerifiedFitPin | None = None,
) -> VerifiedFitPin | None:
    """Resolve fit-revision pin for workers; refuse to start if pinned checkpoints exist without a receipt."""
    pin = resolve_fit_pin_for_publish(
        work_root=work_root,
        machine_class_id=machine_class_id,
        live_script_hashes=live_script_hashes,
        live_t1_reg_sha=live_t1_reg_sha,
        live_a4_reg_sha=live_a4_reg_sha,
        manifest_path=manifest_path,
        receipt_path=receipt_path,
        preverified=preverified,
    )
    if pin is not None:
        return pin

    wpath = Path(work_root)
    if (wpath / "fit_revision_manifest.json").is_file():
        raise FitPinError(
            f"{wpath} contains fit_revision_manifest.json; supply fit_revision_manifest and a passing "
            "refit_check_receipt to resume without replacing pinned checkpoints"
        )
    live_scripts = dict(live_script_hashes)
    for cdir in _iter_committed_checkpoint_dirs(wpath):
        meta_path = cdir / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, Mapping) and meta.get("script_hashes") != live_scripts:
            raise FitPinError(
                f"refusing to start worker on {wpath}: checkpoint {cdir.name} comes from a different code "
                "revision (script_hashes mismatch); supply fit_revision_manifest and a passing "
                "refit_check_receipt to resume rather than silently refitting"
            )
        if isinstance(meta, Mapping) and live_a4_reg_sha is not None:
            exec_id = meta.get("execution_id")
            fit_key = exec_id.get("fit_key") if isinstance(exec_id, Mapping) else None
            if (
                isinstance(fit_key, Mapping)
                and bool(fit_key.get("registry_fit_key"))
                and meta.get("registry_sha256") != live_a4_reg_sha
            ):
                raise FitPinError(
                    f"refusing to start worker on {wpath}: A4 checkpoint {cdir.name} comes from a different "
                    "registry revision (registry_sha256 mismatch); supply fit_revision_manifest and a passing "
                    "refit_check_receipt to resume rather than silently refitting"
                )
    return None


def verify_manifest_fit_pin_record(bundle_manifest: Mapping[str, object]) -> None:
    """Audit-time check for ``fit_revision_pin`` and ``refit_check_receipt_sha256`` in bundle manifests."""
    has_pin = "fit_revision_pin" in bundle_manifest
    has_rsha = "refit_check_receipt_sha256" in bundle_manifest
    if not has_pin and not has_rsha:
        return
    if not (has_pin and has_rsha):
        raise FitPinError("bundle manifest must record both fit_revision_pin and refit_check_receipt_sha256")
    rsha = bundle_manifest["refit_check_receipt_sha256"]
    if not _is_hex64(rsha):
        raise FitPinError(f"invalid refit_check_receipt_sha256 in bundle manifest: {rsha!r}")
    pin = bundle_manifest["fit_revision_pin"]
    if not isinstance(pin, Mapping):
        raise FitPinError("fit_revision_pin in bundle manifest must be a mapping")
    if pin.get("schema_version") != FIT_REVISION_PIN_SCHEMA:
        raise FitPinError(f"unexpected fit_revision_pin schema_version: {pin.get('schema_version')!r}")
    if not _is_hex64(pin.get("manifest_sha256")):
        raise FitPinError("invalid fit_revision_pin.manifest_sha256")
    if pin.get("receipt_sha256") != rsha:
        raise FitPinError("fit_revision_pin.receipt_sha256 disagrees with refit_check_receipt_sha256")
    if pin.get("machine_class_id") != bundle_manifest.get("machine_class_id"):
        raise FitPinError("fit_revision_pin.machine_class_id disagrees with bundle machine_class_id")
    _validate_script_hashes_map(pin.get("script_hashes"), "bundle manifest fit_revision_pin")
    reg_map = pin.get("registry_sha256")
    if not isinstance(reg_map, Mapping):
        raise FitPinError("fit_revision_pin.registry_sha256 must be a mapping")
    t1_reg = reg_map.get("t1")
    a4_reg = reg_map.get("a4")
    if (t1_reg is not None and not _is_hex64(t1_reg)) or (a4_reg is not None and not _is_hex64(a4_reg)):
        raise FitPinError("invalid fit_revision_pin.registry_sha256 entry")
    if t1_reg is None and a4_reg is None:
        raise FitPinError("fit_revision_pin.registry_sha256 must pin at least one registry")


def resolve_fit_pin_for_audit(
    bundle_manifest: Mapping[str, object],
    *,
    work_root: Path | None,
    manifest_path: Path | None,
    receipt_path: Path | None,
) -> VerifiedFitPin | None:
    """Verify optional fit-revision manifest and receipt during bundle auditing."""
    verify_manifest_fit_pin_record(bundle_manifest)
    if manifest_path is None and receipt_path is None:
        return None
    if manifest_path is None or receipt_path is None:
        raise FitPinError("auditing with a fit-revision pin requires both fit_revision_manifest and refit_check_receipt")
    if "fit_revision_pin" not in bundle_manifest:
        raise FitPinError("fit_revision_manifest/refit_check_receipt supplied for bundle without fit_revision_pin")
    if work_root is None:
        raise FitPinError("verifying refit_check_receipt during audit requires work_root")
    pin = verify_refit_check_receipt(
        manifest_path,
        receipt_path,
        work_root=work_root,
        machine_class_id=str(bundle_manifest["machine_class_id"]),
        live_script_hashes=cast(Mapping[str, str], bundle_manifest["script_hashes"]),
    )
    rec = cast(Mapping[str, object], bundle_manifest["fit_revision_pin"])
    if pin.manifest_sha256 != rec.get("manifest_sha256"):
        raise FitPinError("fit_revision_manifest does not match bundle manifest fit_revision_pin.manifest_sha256")
    if pin.receipt_sha256 != bundle_manifest.get("refit_check_receipt_sha256"):
        raise FitPinError("refit_check_receipt does not match bundle manifest refit_check_receipt_sha256")
    return pin


def verify_audit_checkpoint_provenance(
    bundle_manifest: Mapping[str, object],
    meta: Mapping[str, object],
    fit_pin: VerifiedFitPin | None,
) -> None:
    """Check a work_root checkpoint's provenance at audit time against bundle live hashes or verified pin."""
    live_scripts = bundle_manifest.get("script_hashes")
    if isinstance(live_scripts, Mapping) and meta.get("script_hashes") == dict(live_scripts):
        exec_id = meta.get("execution_id")
        fit_key = exec_id.get("fit_key") if isinstance(exec_id, Mapping) else None
        is_a4 = isinstance(fit_key, Mapping) and bool(fit_key.get("registry_fit_key"))
        if not is_a4 or meta.get("registry_sha256") == bundle_manifest.get("registry_sha256"):
            return
    if fit_pin is not None and fit_pin.matches_checkpoint_provenance(meta):
        return
    raise FitPinError(
        f"checkpoint {meta.get('key_digest')!r} provenance does not match bundle live revision "
        "and no verified refit-check receipt authorizes it"
    )
