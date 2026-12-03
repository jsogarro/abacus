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
a fit copied into another fit's slot is refused; its caller names the freeze it expects, and a fit
from another freeze is refused. The payload files carry no hash of their own. Under
Arm 5 there is no attention or graph embedding (D-061) and ``forecasts.json``
says ``"graph_outputs": "none"``. Nothing is written outside the caller's root.

A scored panel is the run-level record 6b scores: ``root/panels/<name>/`` holds ``panel.csv``
(one row per model, case, arm, fold, horizon and origin, with the target, the forecast and
whether the row is scored), ``mase_reference.csv`` (the MASE scale per scored fold and horizon)
and ``panel_manifest.json``, written last, with SHA-256 digests of the panel, its scoring mask,
its targets and the reference. ``read_panel`` recomputes every digest from the files and, like
``read_fit``, refuses a panel from a freeze other than the one its caller names.

The benchmark freeze, ``root/benchmarks/freeze.json``, holds every benchmark family's frozen winner per horizon
(``FrozenConfig``). Each family adds its own entries once, the OOS reruns ``verify_freeze`` against the entries read
back from disk, and the SHA-256 of the file is the ``freeze_digest`` of the ``benchmarks-test`` panel.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Hashable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from abacus_core.attribution import ARM_MODEL_IDS
from abacus_core.benchmarks.tuning import FrozenConfig
from abacus_core.experiment_contracts import ExperimentRun
from abacus_core.model.walkforward import EnsembleForecast, FitResult, RunSpec
from abacus_core.run_manifest import config_digest, read_manifest, write_manifest

_V2_PANEL_IDS = {"arm1": "stgnn-v2", "arm4": "stgnn-v2-arm4", "arm5": "stgnn-v2-arm5"}
_V1_1_PANEL_IDS = {"arm1": "stgnn-v1_1", "arm4": "stgnn-v1_1-arm4", "arm5": "stgnn-v1_1-arm5"}
_V2_1_PANEL_IDS = {"arm1": "stgnn-v2_1", "arm4": "stgnn-v2_1-arm4", "arm5": "stgnn-v2_1-arm5"}


def panel_model_id(network: str, arm: str, screen: str = "original") -> str:
    """The panel ``model_id`` for ``(network, arm, screen)``. v1 original matches ``ARM_MODEL_IDS``."""
    if screen == "original":
        if network == "v1":
            try:
                return ARM_MODEL_IDS[arm]
            except KeyError as exc:
                raise ValueError(f"unknown arm {arm!r}") from exc
        if network == "v2":
            try:
                return _V2_PANEL_IDS[arm]
            except KeyError as exc:
                raise ValueError(f"unknown arm {arm!r}") from exc
        raise ValueError(f"network must be 'v1' or 'v2', got {network!r}")
    if screen == "power":
        table = _V1_1_PANEL_IDS if network == "v1" else _V2_1_PANEL_IDS if network == "v2" else None
        if table is None:
            raise ValueError(f"network must be 'v1' or 'v2', got {network!r}")
        try:
            return table[arm]
        except KeyError as exc:
            raise ValueError(f"unknown arm {arm!r}") from exc
    raise ValueError(f"screen must be 'original' or 'power', got {screen!r}")

MANIFEST = "manifest.json"
FORECASTS = "forecasts.json"
OUTPUTS = "outputs.npz"
DEVICE_CLASS = "device_class.json"
_CONFIG_IDENTITY = ("case", "arm", "horizon", "fold_id", "inputs_digest", "device", "freeze_digest")
_SHA256 = re.compile(r"[0-9a-f]{64}")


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


def _check_freeze_digest(freeze_digest: object) -> None:
    if freeze_digest is not None and (type(freeze_digest) is not str or not _SHA256.fullmatch(freeze_digest)):
        raise ValueError(f"freeze_digest must be a lowercase SHA-256 hex digest or None, got {freeze_digest!r}")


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
    result: FitResult, root: Path, *, code_commit: str, prereg_hash: str, freeze_digest: str | None,
    run_id: str | None = None,
) -> Path:
    """Write one fit under ``root`` and return its directory; refuse a fit already written.

    ``freeze_digest`` names the tuning freeze the fit ran under, or ``None`` outside one; it is part of
    ``config_hash``, so fits from different freezes never share one, and ``read_fit`` refuses a fit from
    a freeze other than the one its caller names.
    """
    spec = result.spec
    target = artefact_dir(root, spec)
    if not all(isinstance(e.reason, str) and isinstance(e.detail, str) for e in result.test_exclusions):
        raise ValueError("a test exclusion needs a string reason and detail")
    if not isinstance(result.device_class, dict) or result.device_class.get("device") != result.device:
        raise ValueError("a fit needs a device class that names the device it ran on")
    _check_freeze_digest(freeze_digest)
    identity = {"case": spec.case, "arm": spec.arm, "horizon": spec.horizon, "fold_id": spec.fold_id,
                "seed": spec.seed, "inputs_digest": result.inputs_digest, "device": result.device,
                "freeze_digest": freeze_digest}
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


def read_fit(path: Path, *, freeze_digest: str | None) -> PersistedFit:
    """Read one fit's directory, verifying the manifest's hashes, its ``config_hash``, its place under the root
    and that it ran under ``freeze_digest`` (``None`` reads only a fit written outside any freeze)."""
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
    if identity["freeze_digest"] != freeze_digest:
        raise ValueError(f"{path}: the fit ran under freeze {identity['freeze_digest']}, not {freeze_digest}")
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


PANEL_COLUMNS = ("model_id", "case", "arm", "config_id", "fold_id", "h", "origin", "target_value", "forecast", "scored")
MASE_REFERENCE_COLUMNS = ("fold_id", "h", "scale")
PANEL_PERIODS = ("smoke", "validation", "test")
PANEL = "panel.csv"
MASE_REFERENCE = "mase_reference.csv"
PANEL_MANIFEST = "panel_manifest.json"
_PANEL_KEY = ("model_id", "case", "arm", "fold_id", "h", "origin")
_PANEL_DTYPES: dict[Hashable, str] = {
    "model_id": "str", "case": "str", "arm": "str", "config_id": "str", "fold_id": "int64", "h": "int64",
    "target_value": "float64", "forecast": "float64", "scored": "bool"}
_REFERENCE_DTYPES: dict[Hashable, str] = {"fold_id": "int64", "h": "int64", "scale": "float64"}
_PANEL_MANIFEST_KEYS = {"period", "code_commit", "freeze_digest", "rows", "panel_digest", "mask_digest",
                        "target_digest", "mase_reference_digest"}


class StoredPanel(NamedTuple):
    panel: pd.DataFrame
    mase_reference: pd.DataFrame
    manifest: dict[str, object]


def panel_from_ensemble(
    forecasts: Sequence[EnsembleForecast], target_frames: Mapping[int, pd.DataFrame], *, model_id: str, config_id: str,
) -> pd.DataFrame:
    """One panel row per seed-ensemble forecast: its target from ``target_frames[h]``, scored when both are finite."""
    targets = {}
    for h, frame in target_frames.items():
        origins = pd.to_datetime(frame["origin"])                        # dup-checked as dates, not as spellings
        if origins.duplicated().any():
            raise ValueError(f"the target frame for h = {h} repeats an origin")
        targets[h] = dict(zip(origins, frame["target_value"]))
    rows = []
    for f in forecasts:
        origin = pd.Timestamp(f.origin)
        if origin not in targets.get(f.horizon, {}):
            raise ValueError(f"no target at h = {f.horizon} for origin {origin.date()}")
        target = float(targets[f.horizon][origin])
        rows.append({"model_id": model_id, "case": f.case, "arm": f.arm, "config_id": config_id, "fold_id": f.fold_id,
                     "h": f.horizon, "origin": origin, "target_value": target, "forecast": float(f.mean),
                     "scored": bool(np.isfinite(target) and np.isfinite(f.mean))})
    return pd.DataFrame(rows, columns=PANEL_COLUMNS)


def panel_from_benchmark(frame: pd.DataFrame, *, model_id: str, case: str, arm: str, config_id: str) -> pd.DataFrame:
    """Panel rows for one benchmark's ``(fold_id, h, origin, target_value, forecast)`` frame, scored when both are finite.

    The frame is the 6a.2.4 harness shape; columns beyond those five are dropped, so a benchmark joins the
    ST-GNN in one panel without either module importing the other.
    """
    columns = ("fold_id", "h", "origin", "target_value", "forecast")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{model_id}: benchmark frame is missing columns {missing}")
    rows = frame.loc[:, list(columns)].assign(origin=pd.to_datetime(frame["origin"]))   # dup-checked as dates
    if rows.duplicated(["fold_id", "h", "origin"]).any():
        raise ValueError(f"{model_id}: benchmark frame repeats a (fold_id, h, origin)")
    target, forecast = rows["target_value"].to_numpy(dtype=float), rows["forecast"].to_numpy(dtype=float)
    rows = rows.assign(model_id=model_id, case=case, arm=arm, config_id=config_id,
                       scored=np.isfinite(target) & np.isfinite(forecast))
    return rows.loc[:, list(PANEL_COLUMNS)].reset_index(drop=True)


def _exact_columns(frame: pd.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing, extra = sorted(set(columns) - set(frame.columns)), sorted(set(frame.columns) - set(columns))
    if missing or extra or len(frame.columns) != len(columns):
        raise ValueError(f"{what} needs exactly the columns {columns}; missing {missing}, extra {extra}")


def _canonical_csv(frame: pd.DataFrame, columns: Sequence[str], sort: Sequence[str]) -> bytes:
    """The one byte form every panel digest is taken over: sorted rows, ISO dates, round-tripping floats."""
    table = frame.loc[:, list(columns)].sort_values(list(sort), kind="mergesort")
    return table.to_csv(index=False, float_format="%.17g", date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")


def _panel_digests(panel: pd.DataFrame, reference: pd.DataFrame) -> dict[str, str]:
    def sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    targets = panel.loc[:, ["h", "origin", "target_value"]].drop_duplicates()
    return {
        "panel_digest": sha(_canonical_csv(panel, PANEL_COLUMNS, _PANEL_KEY)),
        "mask_digest": sha(_canonical_csv(panel, (*_PANEL_KEY, "scored"), _PANEL_KEY)),
        "target_digest": sha(_canonical_csv(targets, ("h", "origin", "target_value"), ("h", "origin"))),
        "mase_reference_digest": sha(_canonical_csv(reference, MASE_REFERENCE_COLUMNS, ("fold_id", "h"))),
    }


def _checked_panel(panel: pd.DataFrame, reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Typed, sorted copies of a panel and its MASE reference, or ``ValueError`` naming what is wrong."""
    _exact_columns(panel, PANEL_COLUMNS, "the panel")
    _exact_columns(reference, MASE_REFERENCE_COLUMNS, "the MASE reference")
    if panel["scored"].dtype != bool:
        raise ValueError("scored must be boolean")
    for frame, column in ((panel, "fold_id"), (panel, "h"), (reference, "fold_id"), (reference, "h")):
        if not (pd.api.types.is_integer_dtype(frame[column])         # a cast would truncate 0.9 to 0
                and frame[column].between(0, 2**31 - 1).all()):          # or wrap a uint64 to -1
            raise ValueError(f"{column} must be an integer column in 0..2**31-1")
    for column in ("model_id", "case", "arm", "config_id"):              # no byte the CSV parser could drop or split
        if not all(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]+", value) for value in panel[column]):
            raise ValueError(f"{column} must hold non-empty tokens of letters, digits, '_', '.', ':' or '-'")
    if not all(isinstance(o, pd.Timestamp) and o.tz is None and o == o.normalize() for o in panel["origin"]):
        raise ValueError("every origin must be a timezone-naive date with no time of day")   # the CSV keeps the date only
    panel = panel.astype(_PANEL_DTYPES).assign(origin=pd.to_datetime(panel["origin"]))
    reference = reference.astype(_REFERENCE_DTYPES)
    if panel.duplicated(list(_PANEL_KEY)).any():
        raise ValueError(f"the panel repeats a {_PANEL_KEY} key")
    if panel.drop_duplicates(["h", "origin", "target_value"]).duplicated(["h", "origin"]).any():
        raise ValueError("the panel needs one target per (h, origin); two rows disagree")
    scored = panel[panel["scored"]]
    if not (np.isfinite(scored["target_value"]).all() and np.isfinite(scored["forecast"]).all()):
        raise ValueError("a scored row needs a finite target and forecast")
    if reference.duplicated(["fold_id", "h"]).any():
        raise ValueError("the MASE reference repeats a (fold_id, h)")
    scales = dict(zip(zip(reference["fold_id"], reference["h"]), reference["scale"]))
    for key in sorted(set(zip(scored["fold_id"], scored["h"]))):
        scale = scales.get(key)
        if scale is None or not (np.isfinite(scale) and scale > 0):
            raise ValueError(f"scored (fold_id, h) = {key} needs a finite positive MASE scale, got {scale}")
    return (panel.sort_values(list(_PANEL_KEY), kind="mergesort").reset_index(drop=True),
            reference.sort_values(["fold_id", "h"], kind="mergesort").reset_index(drop=True))


def _check_panel_identity(period: object, code_commit: object, freeze_digest: object) -> None:
    if period not in PANEL_PERIODS:
        raise ValueError(f"period must be one of {PANEL_PERIODS}, got {period!r}")
    _check_freeze_digest(freeze_digest)
    if period == "test" and freeze_digest is None:
        raise ValueError("a test-period panel needs the freeze_digest it ran under")
    if type(code_commit) is not str or not re.fullmatch(r"[0-9a-f]{40}", code_commit):
        raise ValueError("code_commit must be the full 40-character lowercase git hash")


def write_panel(
    panel: pd.DataFrame, mase_reference: pd.DataFrame, root: Path, *, name: str, period: str, code_commit: str,
    freeze_digest: str | None,
) -> Path:
    """Write a scored panel under ``root/panels/<name>/`` and return the directory; refuse one already written.

    Everything is checked before anything is written; a test-period panel must name the freeze it ran under.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,99}", name):
        raise ValueError(f"panel name must be up to 100 lowercase letters, digits, '_' or '-', got {name!r}")
    _check_panel_identity(period, code_commit, freeze_digest)
    panel, mase_reference = _checked_panel(panel, mase_reference)
    target = root / "panels" / name
    if (target / PANEL_MANIFEST).exists():
        raise FileExistsError(f"{target} already holds a panel; write a rerun under a new name")
    target.mkdir(parents=True, exist_ok=True)
    _write_durable(target / PANEL, _canonical_csv(panel, PANEL_COLUMNS, _PANEL_KEY))
    _write_durable(target / MASE_REFERENCE, _canonical_csv(mase_reference, MASE_REFERENCE_COLUMNS, ("fold_id", "h")))
    _fsync_dir(target)
    manifest = {"period": period, "code_commit": code_commit, "freeze_digest": freeze_digest, "rows": len(panel),
                **_panel_digests(panel, mase_reference)}
    _write_durable(target / PANEL_MANIFEST, (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8"))
    _fsync_dir(target)
    return target


def read_panel(path: Path, *, freeze_digest: str | None) -> StoredPanel:
    """Read a panel directory, recomputing every digest, and refuse one from a freeze other than ``freeze_digest``."""
    manifest: dict[str, object] = json.loads((path / PANEL_MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.keys() != _PANEL_MANIFEST_KEYS:
        raise ValueError(f"{path}: the panel manifest needs exactly {sorted(_PANEL_MANIFEST_KEYS)}")
    if manifest["freeze_digest"] != freeze_digest:
        raise ValueError(f"{path}: the panel ran under freeze {manifest['freeze_digest']}, not {freeze_digest}")
    try:
        _check_panel_identity(manifest["period"], manifest["code_commit"], manifest["freeze_digest"])
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    # round_trip: the default float parser can land an ulp away from the value written
    panel = pd.read_csv(path / PANEL, dtype=_PANEL_DTYPES, parse_dates=["origin"], keep_default_na=False,
                        na_values={"target_value": [""], "forecast": [""]}, float_precision="round_trip")
    reference = pd.read_csv(path / MASE_REFERENCE, dtype=_REFERENCE_DTYPES, keep_default_na=False,
                            na_values={"scale": [""]}, float_precision="round_trip")
    panel, reference = _checked_panel(panel, reference)
    for name, frame, columns, sort in ((PANEL, panel, PANEL_COLUMNS, _PANEL_KEY),
                                       (MASE_REFERENCE, reference, MASE_REFERENCE_COLUMNS, ("fold_id", "h"))):
        if (path / name).read_bytes() != _canonical_csv(frame, columns, sort):   # bytes the parser hid count too
            raise ValueError(f"{path}: {name} is not in the canonical form write_panel writes")
    if len(panel) != manifest["rows"]:
        raise ValueError(f"{path}: the panel has {len(panel)} rows, the manifest {manifest['rows']}")
    for key, digest in _panel_digests(panel, reference).items():
        if digest != manifest[key]:
            raise ValueError(f"{path}: the files do not reproduce the manifest's {key}")
    return StoredPanel(panel, reference, manifest)


BENCHMARK_FREEZE = "benchmarks/freeze.json"
_FROZEN_TYPES = {"family": str, "h": int, "candidate_id": str, "config_hash": str, "pooled_mse": float}


class StoredFreeze(NamedTuple):
    configs: dict[tuple[str, int], FrozenConfig]
    digest: str


def _freeze_bytes(configs: Mapping[tuple[str, int], FrozenConfig]) -> bytes:
    records = [{name: getattr(configs[key], name) for name in _FROZEN_TYPES} for key in sorted(configs)]
    return (json.dumps(records, sort_keys=True) + "\n").encode("utf-8")


def read_benchmark_freeze(root: Path) -> StoredFreeze:
    """Read ``root/benchmarks/freeze.json``, refusing a malformed or non-canonical file, with its SHA-256."""
    path = root / BENCHMARK_FREEZE
    contents = path.read_bytes()
    records = json.loads(contents)
    if not isinstance(records, list):
        raise ValueError(f"{path}: the benchmark freeze must be a list of frozen configurations")
    configs: dict[tuple[str, int], FrozenConfig] = {}
    for record in records:
        if not isinstance(record, dict) or record.keys() != _FROZEN_TYPES.keys() or any(
                type(record[name]) is not kind for name, kind in _FROZEN_TYPES.items()):
            raise ValueError(f"{path}: each entry needs exactly {sorted(_FROZEN_TYPES)} with their types, got {record!r}")
        if not _SHA256.fullmatch(record["config_hash"]):
            raise ValueError(f"{path}: config_hash must be a lowercase SHA-256 hex digest, got {record['config_hash']!r}")
        config = FrozenConfig(**record)
        configs[(config.family, config.h)] = config
    if contents != _freeze_bytes(configs):                     # also refuses a repeated (family, h)
        raise ValueError(f"{path}: the file is not in the canonical form write_benchmark_freeze writes")
    return StoredFreeze(configs, hashlib.sha256(contents).hexdigest())


def write_benchmark_freeze(root: Path, frozen: Sequence[FrozenConfig]) -> None:
    """Add one family's frozen winners to ``root/benchmarks/freeze.json``; refuse a (family, h) frozen already."""
    if not frozen:
        raise ValueError("nothing to freeze")
    adding = {(f.family, f.h): f for f in frozen}
    if len(adding) != len(frozen):
        raise ValueError("the frozen configurations: one (family, h) repeats")
    path = root / BENCHMARK_FREEZE
    configs = read_benchmark_freeze(root).configs if path.exists() else {}
    if clash := sorted(adding.keys() & configs.keys()):
        raise ValueError(f"{path} already freezes {clash}; a rerun goes to a new root")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_durable(path, _freeze_bytes(configs | adding))
    _fsync_dir(path.parent)


def persist_benchmark_freeze(root: Path, frozen_by_h: Mapping[int, FrozenConfig]) -> dict[int, FrozenConfig]:
    """Write one family's frozen winners under ``root`` and return them as read back, for the OOS rerun to verify."""
    if any(config.h != h for h, config in frozen_by_h.items()):
        raise ValueError("the frozen configurations must be keyed by their own horizon")
    write_benchmark_freeze(root, list(frozen_by_h.values()))
    stored = read_benchmark_freeze(root).configs
    return {h: stored[(config.family, h)] for h, config in frozen_by_h.items()}


def write_benchmark_panel(
    frames: Mapping[str, pd.DataFrame], mase_denominators: pd.DataFrame, root: Path, *, period: str, code_commit: str,
    freeze_digest: str | None,
) -> StoredPanel:
    """Write every benchmark's frame as one ``benchmarks-<period>`` panel and return it as read back.

    A benchmark row is ``case="cpi_only"``, ``arm="arm1"`` and ``config_id`` = its ``model_id``; the MASE reference is
    ``mase_denominators`` (``fold_id``, ``horizon_m``, ``mase_denominator``) restricted to the panel's pairs.
    """
    if not frames:
        raise ValueError("no benchmark frames to write")
    panel = pd.concat([panel_from_benchmark(frame, model_id=model_id, case="cpi_only", arm="arm1", config_id=model_id)
                       for model_id, frame in frames.items()], ignore_index=True)
    reference = mase_denominators.rename(columns={"horizon_m": "h", "mase_denominator": "scale"})[
        list(MASE_REFERENCE_COLUMNS)].merge(panel[["fold_id", "h"]].drop_duplicates(), on=["fold_id", "h"])
    path = write_panel(panel, reference, root, name=f"benchmarks-{period}", period=period, code_commit=code_commit,
                       freeze_digest=freeze_digest)
    stored = read_panel(path, freeze_digest=freeze_digest)
    if set(stored.panel["model_id"]) != set(frames):
        raise RuntimeError(f"{path} does not hold every benchmark")
    return stored
