"""Task 6a.2.5: per-fit artefacts for interpretability (7.2) and run identity (Invariant 7).

One directory per fit, ``root/<case>/<arm>/hNN/foldNNN/seedN/``, holding
``forecasts.json`` (the forecasts, the declared test exclusions, losses, node order and
wall time), ``outputs.npz`` (encoder output, attention and embeddings at the origin step,
and the graph they refer to) and ``manifest.json`` (the ``run_manifest`` document). Every file is
written atomically and fsynced, the directory is fsynced after the payload renames
and again after the manifest, and the manifest goes last, so a directory without one
is an unfinished fit and is rewritten; a directory with one is never overwritten,
and a rerun goes to a new root. The manifest's ``config_hash`` covers the spec, the
digest of the inputs the fit read and the device it ran on. The device class (GPU name, CUDA, torch and driver
versions) is recorded in ``forecasts.json`` outside every hash, and the first fit written to a root pins it in
``device_class.json``: a later fit from another class is refused, so one root is one device class (D-080).
The manifest's ``gpu_hours`` is the fit's own wall time over 3600 for a cuda fit: device-hours of that fit,
which overstates rented hours when workers share a GPU, so budgeting reads the run-level ``gpu_hours`` in
``timing.json`` instead. ``forecasts.json`` repeats that identity, and
``read_fit`` recomputes ``config_hash`` from it and checks it against the directory, so
a fit copied into another fit's slot is refused. The payload files carry no hash of their own. Under
Arm 5 there is no attention or graph embedding (D-061) and ``forecasts.json``
says ``"graph_outputs": "none"``. Nothing is written outside the caller's root.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from abacus_core.experiment_contracts import ExperimentRun
from abacus_core.model.walkforward import FitResult, RunSpec
from abacus_core.run_manifest import config_digest, read_manifest, write_manifest

MANIFEST = "manifest.json"
FORECASTS = "forecasts.json"
OUTPUTS = "outputs.npz"
DEVICE_CLASS = "device_class.json"
_CONFIG_IDENTITY = ("case", "arm", "horizon", "fold_id", "inputs_digest", "device")


def _write_durable(path: Path, contents: bytes) -> None:
    """Atomic replacement after fsync, as ``write_manifest`` does, so a crash leaves no torn file."""
    with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
                                     delete=False) as temporary:
        temporary.write(contents)
        temporary.flush()
        os.fsync(temporary.fileno())
    os.replace(temporary.name, path)


def _fsync_dir(path: Path) -> None:
    """Make the renames inside ``path`` durable; a file fsync does not cover its directory entry."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _config_hash(hyperparameters: Mapping[str, object], identity: Mapping[str, object]) -> str:
    return config_digest(dict(hyperparameters) | {name: identity[name] for name in _CONFIG_IDENTITY})


def _claim_root(root: Path, device_class: Mapping[str, str | None]) -> None:
    """Pin ``root`` to one device class on its first fit and refuse a fit from any other (D-080)."""
    root.mkdir(parents=True, exist_ok=True)
    claimed = root / DEVICE_CLASS
    wanted = json.dumps(device_class, sort_keys=True) + "\n"
    if not claimed.exists():
        _write_durable(claimed, wanted.encode("utf-8"))
    elif claimed.read_text(encoding="utf-8") != wanted:
        raise ValueError(f"{root} holds fits from another device class ({claimed.read_text(encoding='utf-8').strip()}); "
                         f"this fit ran on {wanted.strip()}. One registered run is one device class; use a new root")


def prereg_digest(project_root: Path) -> str:
    """SHA-256 of the pre-registration as checked out, the ``prereg_hash`` a fit's manifest carries."""
    return hashlib.sha256((project_root / "docs/preregistration.md").read_bytes()).hexdigest()


def artefact_dir(root: Path, spec: RunSpec) -> Path:
    """Where one fit's artefacts live; stable, so 7.2.1 can glob a (case, arm, h, fold) for its seeds."""
    return root / spec.case / spec.arm / f"h{spec.horizon:02d}" / f"fold{spec.fold_id:03d}" / f"seed{spec.seed}"


class PersistedFit(NamedTuple):
    manifest: ExperimentRun
    record: dict[str, object]                 # forecasts.json
    arrays: dict[str, NDArray[np.generic]]    # outputs.npz


def write_fit(
    result: FitResult, root: Path, *, code_commit: str, prereg_hash: str, run_id: str | None = None
) -> Path:
    """Write one fit under ``root`` and return its directory; refuse a fit already written."""
    spec = result.spec
    target = artefact_dir(root, spec)
    if not all(isinstance(e.reason, str) and isinstance(e.detail, str) for e in result.test_exclusions):
        raise ValueError("a test exclusion needs a string reason and detail")
    if not isinstance(result.device_class, dict) or result.device_class.get("device") != result.device:
        raise ValueError("a fit needs a device class that names the device it ran on")
    identity = {"case": spec.case, "arm": spec.arm, "horizon": spec.horizon, "fold_id": spec.fold_id,
                "seed": spec.seed, "inputs_digest": result.inputs_digest, "device": result.device}
    if (target / MANIFEST).exists():
        raise FileExistsError(f"{target} already holds a finished fit; write a rerun to a new root")
    run = ExperimentRun(
        run_id=run_id or f"{spec.case}-{spec.arm}-h{spec.horizon:02d}-fold{spec.fold_id:03d}-seed{spec.seed}",
        code_commit=code_commit,
        config_hash=_config_hash(spec.hyperparameters, identity),
        prereg_hash=prereg_hash,
        seed=spec.seed,
        hyperparameters=spec.hyperparameters,
        arm=spec.arm,
        timestamp=datetime.now(UTC),
        gpu_hours=result.wall_seconds / 3600 if result.device == "cuda" else 0.0,
    )
    _claim_root(root, result.device_class)
    target.mkdir(parents=True, exist_ok=True)
    arrays = {"h0": result.h0.numpy(), "edge_index": result.edge_index.numpy(), "edge_type": result.edge_type.numpy()}
    arrays |= {f"attention_{layer}": a.numpy() for layer, a in enumerate(result.attention)}
    arrays |= {f"embedding_{depth}": e.numpy() for depth, e in enumerate(result.embeddings, start=1)}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    _write_durable(target / OUTPUTS, buffer.getvalue())
    record = {
        "identity": identity,
        "device_class": result.device_class,
        "model_id": result.forecasts[0].model_id if result.forecasts else None,
        "forecasts": [{"origin": f.origin.isoformat(), "target_date": f.target_date.isoformat(), "value": f.value}
                      for f in result.forecasts],
        "exclusions": [{"position": int(e.position), "month": str(e.month), "reason": e.reason, "detail": e.detail}
                       for e in result.test_exclusions],
        "losses": list(result.losses),
        "node_ids": list(result.node_ids),
        "graph_outputs": "origin_step" if result.attention else "none",
        "wall_seconds": result.wall_seconds,
    }
    _write_durable(target / FORECASTS, (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    _fsync_dir(target)
    write_manifest(run, target / MANIFEST, seed_record=result.seed_record)
    _fsync_dir(target)
    return target


def read_fit(path: Path) -> PersistedFit:
    """Read one fit's directory, verifying the manifest's hashes, its ``config_hash`` and its place under the root."""
    manifest = read_manifest(path / MANIFEST)
    record: dict[str, object] = json.loads((path / FORECASTS).read_text(encoding="utf-8"))
    identity = record.get("identity")
    if not isinstance(identity, dict):
        raise ValueError(f"{path}: forecasts.json carries no fit identity")
    missing = {*_CONFIG_IDENTITY, "seed"} - identity.keys()
    if missing == {"device"}:
        raise ValueError(f"{path}: forecasts.json is missing field `device`; the fit was written before the device "
                         "joined the fit identity (D-080); refit it")
    if missing:
        raise ValueError(f"{path}: forecasts.json carries no fit identity (missing {sorted(missing)})")
    recorded = record.get("device_class")
    if not isinstance(recorded, dict) or recorded.get("device") != identity["device"]:
        raise ValueError(f"{path}: forecasts.json is missing a device_class that matches the identity's device; refit it")
    if _config_hash(manifest.hyperparameters, identity) != manifest.config_hash:
        raise ValueError(f"{path}: forecasts.json does not reproduce the manifest's config_hash")
    expected = (identity["case"], identity["arm"], f"h{identity['horizon']:02d}", f"fold{identity['fold_id']:03d}",
                f"seed{identity['seed']}")
    if path.resolve().parts[-5:] != expected or (manifest.arm, manifest.seed) != (identity["arm"], identity["seed"]):
        raise ValueError(f"{path}: the fit does not match its directory {'/'.join(expected)}")
    record["exclusions"] = _checked_exclusions(path, record)
    with np.load(path / OUTPUTS, allow_pickle=False) as stored:
        arrays: dict[str, NDArray[np.generic]] = {name: stored[name] for name in stored.files}
    return PersistedFit(manifest, record, arrays)


def _checked_exclusions(path: Path, record: Mapping[str, object]) -> list[dict[str, object]]:
    """The stored exclusions, structurally checked; a record written before the field has none."""
    found = record.get("exclusions", [])
    if not isinstance(found, list):
        raise ValueError(f"{path}: exclusions is not a list")
    origin_months = {str(f["origin"])[:7] for f in record["forecasts"]}   # type: ignore[attr-defined]
    last = -1
    for entry in found:
        if not (isinstance(entry, dict) and entry.keys() == {"position", "month", "reason", "detail"}):
            raise ValueError(f"{path}: exclusions: an entry lacks exactly position, month, reason and detail")
        position, month, reason, detail = (entry[k] for k in ("position", "month", "reason", "detail"))
        if not (type(position) is int and isinstance(month, str) and isinstance(reason, str)
                and isinstance(detail, str)):
            raise ValueError(f"{path}: exclusions: an entry has the wrong field types")
        if position <= last:
            raise ValueError(f"{path}: exclusions are not in ascending position order without repeats")
        last = position
        try:
            canonical = str(pd.Period(month, freq="M"))
        except ValueError as error:
            raise ValueError(f"{path}: exclusions: month {month!r} is not a month") from error
        if canonical != month:
            raise ValueError(f"{path}: exclusions: month {month!r} is not written YYYY-MM")
        if month in origin_months:
            raise ValueError(f"{path}: exclusions: month {month} also holds a forecast origin")
    return found


def iter_fits(
    root: Path, *, case: str | None = None, arm: str | None = None, horizon: int | None = None,
    fold_id: int | None = None,
) -> Iterator[Path]:
    """Finished fit directories under ``root``, filtered, in (case, arm, h, fold, seed) order."""
    pattern = "/".join([
        case or "*", arm or "*", "*" if horizon is None else f"h{horizon:02d}",
        "*" if fold_id is None else f"fold{fold_id:03d}", "seed*", MANIFEST,
    ])

    def order(path: Path) -> tuple[str, str, int, int, int]:
        c, a, h, f, s = path.relative_to(root).parts
        return c, a, int(h[1:]), int(f[4:]), int(s[4:])

    def is_fit(path: Path) -> bool:
        return re.fullmatch(r"h[0-9]+/fold[0-9]+/seed[0-9]+", "/".join(path.relative_to(root).parts[2:5])) is not None

    yield from sorted((p.parent for p in root.glob(pattern) if is_fit(p.parent)), key=order)
