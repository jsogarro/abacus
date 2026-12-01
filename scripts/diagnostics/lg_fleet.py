"""Multi-box fleet layer for Amendment A3 (placement, archives, pricing, verdicts, plan CLI).

Pure stdlib + lg_registry; never contacts cloud APIs, stores credentials, or imports model code.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
from typing import TypedDict, Unpack, cast

import lg_registry as lgr

CONFIRM_SEEDS: tuple[int, ...] = tuple(range(11, 21))
FLEET_CONFIRM_SEEDS: tuple[int, ...] = tuple(range(31, 41))
DEFAULT_N_TEST = lgr.DEFAULT_N_TEST
DEFAULT_FIT_CONFIG = lgr.DEFAULT_FIT_CONFIG


class FleetError(RuntimeError):
    """Raised when fleet placement, archive, pricing, or verdict invariants fail."""


@dataclass(frozen=True)
class PanelPlacement:
    """Box allocation for one generator panel on one machine class."""

    generator: str
    machine_class: str
    box_count: int

    def __post_init__(self) -> None:
        if self.generator not in lgr.A3_GENERATORS:
            raise FleetError(f"unknown generator panel: {self.generator!r}")
        if not self.machine_class.strip():
            raise FleetError(f"panel {self.generator!r} has empty machine_class")
        if self.box_count < 1:
            raise FleetError(f"panel {self.generator!r} box_count must be >= 1")


@dataclass(frozen=True)
class FleetPlacement:
    """Fleet-wide panel-to-class placement and single T1 host class."""

    panels: Mapping[str, PanelPlacement]
    t1_class: str
    t1_panel: str | None = None

    def __post_init__(self) -> None:
        missing = [g for g in lgr.A3_GENERATORS if g not in self.panels]
        extra = [g for g in self.panels if g not in lgr.A3_GENERATORS]
        if missing or extra:
            raise FleetError(f"placement panels mismatch: missing={missing}, extra={extra}")
        for gen, p in self.panels.items():
            if p.generator != gen:
                raise FleetError(f"panel key {gen!r} disagrees with PanelPlacement.generator {p.generator!r}")
        t1_hosts = [g for g in lgr.A3_GENERATORS if self.panels[g].machine_class == self.t1_class]
        if not t1_hosts:
            raise FleetError(f"t1_class {self.t1_class!r} hosts no generator panel")
        if self.t1_panel is not None and self.t1_panel not in t1_hosts:
            raise FleetError(f"t1_panel {self.t1_panel!r} is not on t1_class {self.t1_class!r}")

    def resolved_t1_panel(self) -> str:
        """First panel in canonical generator order hosted on ``t1_class`` (or explicit ``t1_panel``)."""
        if self.t1_panel is not None:
            return self.t1_panel
        for gen in lgr.A3_GENERATORS:
            if self.panels[gen].machine_class == self.t1_class:
                return gen
        raise FleetError(f"t1_class {self.t1_class!r} hosts no panel")

    def t1_box_id(self) -> str:
        """Single box ID that runs T1 whole."""
        return f"{self.resolved_t1_panel()}:0"

    def all_box_ids(self) -> tuple[str, ...]:
        """Ordered box IDs across all panels."""
        return tuple(
            f"{gen}:{idx}"
            for gen in lgr.A3_GENERATORS
            for idx in range(self.panels[gen].box_count)
        )

    def box_class(self, box_id: str) -> str:
        """Machine class of ``box_id`` (``<generator>:<index>``)."""
        gen, idx_str = _parse_box_id(box_id)
        if gen not in self.panels or not (0 <= idx_str < self.panels[gen].box_count):
            raise FleetError(f"unknown box_id: {box_id!r}")
        return self.panels[gen].machine_class


def _parse_box_id(box_id: str) -> tuple[str, int]:
    parts = box_id.split(":")
    if len(parts) != 2:
        raise FleetError(f"invalid box_id format: {box_id!r}")
    try:
        idx = int(parts[1])
    except ValueError as exc:
        raise FleetError(f"invalid box index in box_id: {box_id!r}") from exc
    return parts[0], idx


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def execution_digest(
    seed: int,
    fit_key: lgr.FitKey,
    machine_class: str,
    *,
    n_test: int = DEFAULT_N_TEST,
    fit_config: Mapping[str, object] | None = None,
) -> str:
    """Runner-identical SHA-256 execution digest delegated to ``lg_registry.execution_digest``."""
    return lgr.execution_digest(seed, fit_key, machine_class, n_test=n_test, fit_config=fit_config)


# ---- Frozen A4 import set (a4_imports.json, A3 rev 14 section 9) ----


@dataclass(frozen=True, slots=True)
class A4ImportEntry:
    """One sealed A4 package fit imported into a same-class fleet run."""

    generator: str
    tier: str
    machine_class: str
    seed: int
    fit_key: lgr.FitKey
    key_digest: str
    source_bundle: str
    checkpoint_sha256: str


@dataclass(frozen=True)
class A4ImportSet:
    """Verified frozen A4 import set consumed by assignment, pricing, and publication."""

    machine_class: str
    pkgh_manifest_sha256: str
    pkgj_manifest_sha256: str
    entries: tuple[A4ImportEntry, ...]
    digests: frozenset[str]
    counts_by_gen_tier: Mapping[str, Mapping[str, int]]
    imports_sha256: str


def hash_checkpoint_dir(checkpoint_dir: Path) -> str:
    """Deterministic SHA-256 over all files inside one committed checkpoint directory."""
    cdir = Path(checkpoint_dir)
    if not cdir.is_dir():
        raise FleetError(f"missing checkpoint directory: {cdir}")
    files = sorted(p for p in cdir.rglob("*") if p.is_file())
    if not files:
        raise FleetError(f"empty checkpoint directory: {cdir}")
    pairs = [
        [p.relative_to(cdir).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()]
        for p in files
    ]
    return hashlib.sha256(_canonical_json_bytes(pairs)).hexdigest()


def _hash_a4_manifest(path: Path, expected_tier: str) -> str:
    mpath = Path(path)
    if not mpath.is_file():
        raise FleetError(f"missing {expected_tier} manifest for a4_imports: {mpath}")
    raw = mpath.read_bytes()
    data = cast(Mapping[str, object], json.loads(raw.decode("utf-8")))
    if str(data.get("tier", "")) != expected_tier:
        raise FleetError(f"expected {expected_tier} manifest at {mpath}, got tier={data.get('tier')!r}")
    return hashlib.sha256(raw).hexdigest()


def _build_a4_import_set(
    machine_class: str,
    pkgh_sha: str,
    pkgj_sha: str,
    entries: Sequence[A4ImportEntry],
    imports_sha: str,
) -> A4ImportSet:
    seen: set[str] = set()
    counts: dict[str, dict[str, int]] = {}
    for entry in entries:
        if entry.machine_class != machine_class:
            raise FleetError(
                f"a4_imports entry {entry.key_digest} class {entry.machine_class!r} != {machine_class!r}"
            )
        if entry.source_bundle not in {"PkgH", "PkgJ"}:
            raise FleetError(f"invalid a4_imports source_bundle {entry.source_bundle!r}")
        if entry.key_digest in seen:
            raise FleetError(f"duplicate key_digest in a4_imports: {entry.key_digest}")
        seen.add(entry.key_digest)
        per_tier = counts.setdefault(entry.generator, {})
        per_tier[entry.tier] = per_tier.get(entry.tier, 0) + 1
    return A4ImportSet(
        machine_class=machine_class,
        pkgh_manifest_sha256=pkgh_sha,
        pkgj_manifest_sha256=pkgj_sha,
        entries=tuple(entries),
        digests=frozenset(seen),
        counts_by_gen_tier=counts,
        imports_sha256=imports_sha,
    )


def seal_a4_imports(
    output_path: Path,
    *,
    machine_class: str,
    pkgh_manifest_path: Path,
    pkgj_manifest_path: Path,
    entries: Sequence[A4ImportEntry],
) -> A4ImportSet:
    """Write and seal ``a4_imports.json`` citing PkgH and PkgJ manifest SHA-256s."""
    pkgh_sha = _hash_a4_manifest(pkgh_manifest_path, "PkgH")
    pkgj_sha = _hash_a4_manifest(pkgj_manifest_path, "PkgJ")
    sorted_entries = sorted(
        entries, key=lambda e: (e.generator, e.tier, e.seed, e.key_digest)
    )
    payload = {
        "schema_version": "a4-imports-v1",
        "machine_class": machine_class,
        "pkgh_manifest_sha256": pkgh_sha,
        "pkgj_manifest_sha256": pkgj_sha,
        "entries": [
            {
                "generator": e.generator,
                "tier": e.tier,
                "machine_class": e.machine_class,
                "seed": int(e.seed),
                "fit_key": [
                    e.fit_key.sample_size,
                    e.fit_key.generator,
                    e.fit_key.regime,
                    e.fit_key.kind,
                    e.fit_key.model_cfg,
                    e.fit_key.edge_token,
                    e.fit_key.draw,
                    e.fit_key.inner_split,
                    e.fit_key.repeat,
                ],
                "key_digest": e.key_digest,
                "source_bundle": e.source_bundle,
                "checkpoint_sha256": e.checkpoint_sha256,
            }
            for e in sorted_entries
        ],
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    imports_sha = hashlib.sha256(raw).hexdigest()
    imp_set = _build_a4_import_set(machine_class, pkgh_sha, pkgj_sha, sorted_entries, imports_sha)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    return imp_set


def load_and_verify_a4_imports(
    imports_path: Path,
    *,
    pkgh_manifest_path: Path,
    pkgj_manifest_path: Path,
    expected_sha256: str | None = None,
) -> A4ImportSet:
    """Load ``a4_imports.json`` and verify its digest and cited PkgH/PkgJ manifests."""
    ipath = Path(imports_path)
    if not ipath.is_file():
        raise FleetError(f"missing a4_imports file: {ipath}")
    raw = ipath.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise FleetError(f"a4_imports SHA-256 mismatch: {actual_sha} != {expected_sha256}")
    data = cast(Mapping[str, object], json.loads(raw.decode("utf-8")))
    pkgh_sha = _hash_a4_manifest(pkgh_manifest_path, "PkgH")
    pkgj_sha = _hash_a4_manifest(pkgj_manifest_path, "PkgJ")
    if str(data.get("pkgh_manifest_sha256", "")) != pkgh_sha:
        raise FleetError("a4_imports pkgh_manifest_sha256 disagrees with PkgH manifest")
    if str(data.get("pkgj_manifest_sha256", "")) != pkgj_sha:
        raise FleetError("a4_imports pkgj_manifest_sha256 disagrees with PkgJ manifest")
    m_class = str(data.get("machine_class", ""))
    parsed: list[A4ImportEntry] = []
    for item in cast(Sequence[Mapping[str, object]], data.get("entries", ())):
        fk_raw = cast(Sequence[object], item["fit_key"])
        fk = lgr.FitKey(
            int(cast(int, fk_raw[0])),
            str(fk_raw[1]),
            str(fk_raw[2]),
            str(fk_raw[3]),
            str(fk_raw[4]),
            str(fk_raw[5]),
            int(cast(int, fk_raw[6])),
            int(cast(int, fk_raw[7])),
            int(cast(int, fk_raw[8])),
        )
        parsed.append(
            A4ImportEntry(
                generator=str(item["generator"]),
                tier=str(item["tier"]),
                machine_class=str(item["machine_class"]),
                seed=int(cast(int, item["seed"])),
                fit_key=fk,
                key_digest=str(item["key_digest"]),
                source_bundle=str(item["source_bundle"]),
                checkpoint_sha256=str(item["checkpoint_sha256"]),
            )
        )
    return _build_a4_import_set(m_class, pkgh_sha, pkgj_sha, parsed, actual_sha)


def resolve_a4_imported_checkpoint(
    a4_imports: A4ImportSet,
    key_digest: str,
    a4_checkpoint_root: Path,
) -> Path:
    """Verify and return an imported A4 checkpoint directory; fail on missing or altered bytes."""
    match = next((e for e in a4_imports.entries if e.key_digest == key_digest), None)
    if match is None:
        raise FleetError(f"key {key_digest} is not in frozen a4_imports set")
    cdir = Path(a4_checkpoint_root) / key_digest[:2] / key_digest
    if not cdir.is_dir():
        raise FleetError(f"imported A4 checkpoint missing (refusing refit): {cdir}")
    actual_sha = hash_checkpoint_dir(cdir)
    if actual_sha != match.checkpoint_sha256:
        raise FleetError(
            f"imported A4 checkpoint altered for {key_digest}: {actual_sha} != {match.checkpoint_sha256}"
        )
    return cdir


@dataclass(frozen=True, slots=True)
class AssignmentEntry:
    """Static assignment of one execution digest to exactly one box."""

    key_digest: str
    generator: str
    machine_class: str
    box_index: int
    box_id: str
    tier: str
    seed: int
    fit_key: lgr.FitKey
    is_t1_copy: bool = False


@dataclass(frozen=True)
class AssignmentTable:
    """Sealed static assignment table across all boxes of a fleet placement."""

    placement: FleetPlacement
    entries: tuple[AssignmentEntry, ...]
    digest_to_box: Mapping[str, str]
    box_to_digests: Mapping[str, tuple[str, ...]]
    table_sha256: str
    run_id: str = "run-0"
    assignment_revision: int = 1
    a4_imports_sha256: str | None = None

    def slice_digests(self, box_id: str, tier: str, seed: int) -> tuple[str, ...]:
        """Sorted key digests statically assigned to ``(box_id, tier, seed)``."""
        return tuple(
            sorted(
                e.key_digest
                for e in self.entries
                if e.box_id == box_id and e.tier == tier and e.seed == int(seed)
            )
        )

    def box_slices(self, box_id: str) -> tuple[tuple[str, int], ...]:
        """Sorted distinct ``(tier, seed)`` slices statically assigned to ``box_id``."""
        return tuple(sorted({(e.tier, e.seed) for e in self.entries if e.box_id == box_id}))

    def tier_seed_boxes(self, tier: str, seed: int) -> tuple[str, ...]:
        """Sorted static box IDs owning at least one key in ``(tier, seed)``."""
        return tuple(
            sorted({e.box_id for e in self.entries if e.tier == tier and e.seed == int(seed)})
        )


def validate_assignment_entries(
    entries: Sequence[AssignmentEntry],
) -> tuple[dict[str, str], dict[str, tuple[str, ...]], str]:
    """Verify every execution digest is assigned to at most one box and hash the table."""
    digest_to_box: dict[str, str] = {}
    by_box: dict[str, list[str]] = {}
    for entry in entries:
        prev_box = digest_to_box.get(entry.key_digest)
        if prev_box is not None:
            raise FleetError(
                f"duplicate assignment for key {entry.key_digest}: {prev_box!r} and {entry.box_id!r}"
            )
        digest_to_box[entry.key_digest] = entry.box_id
        by_box.setdefault(entry.box_id, []).append(entry.key_digest)

    sorted_rows = sorted(
        (e.key_digest, e.box_id, e.machine_class, e.generator, e.tier, e.seed, e.is_t1_copy)
        for e in entries
    )
    table_sha = hashlib.sha256(_canonical_json_bytes(sorted_rows)).hexdigest()
    box_to_digests = {bid: tuple(sorted(digests)) for bid, digests in by_box.items()}
    return digest_to_box, box_to_digests, table_sha


def assert_box_owns_key(table: AssignmentTable, box_id: str, key_digest: str) -> None:
    """Raise ``FleetError`` unless ``key_digest`` is statically assigned to ``box_id``."""
    owner = table.digest_to_box.get(key_digest)
    if owner is None:
        raise FleetError(f"key {key_digest} is not present in assignment table")
    if owner != box_id:
        raise FleetError(f"box {box_id!r} refused key {key_digest} owned by {owner!r}")


_PanelKeyItem = tuple[int, lgr.FitKey] | tuple[str, int, lgr.FitKey]


class _BuildTableOpts(TypedDict, total=False):
    t1_keys: Sequence[tuple[int, lgr.FitKey]]
    t1_reads_by_gen: Mapping[str, Sequence[tuple[int, lgr.FitKey]]] | None
    run_id: str
    assignment_revision: int
    a4_imports: A4ImportSet | None
    n_test: int
    fit_config: Mapping[str, object] | None


def _build_t1_whole_entries(
    placement: FleetPlacement,
    t1_keys: Sequence[tuple[int, lgr.FitKey]],
    *,
    n_test: int,
    fit_config: Mapping[str, object] | None,
) -> list[AssignmentEntry]:
    t1_box = placement.t1_box_id()
    t1_cls = placement.t1_class
    by_digest: dict[str, tuple[int, lgr.FitKey]] = {}
    for seed, fk in t1_keys:
        if fk.generator not in lgr.T1_GENERATORS:
            raise FleetError(f"T1 execution key has non-T1 generator {fk.generator!r}")
        dig = execution_digest(seed, fk, t1_cls, n_test=n_test, fit_config=fit_config)
        if dig in by_digest:
            raise FleetError(f"duplicate T1 execution digest: {dig}")
        by_digest[dig] = (int(seed), fk)
    return [
        AssignmentEntry(
            key_digest=dig,
            generator=fk.generator,
            machine_class=t1_cls,
            box_index=0,
            box_id=t1_box,
            tier="T1",
            seed=seed,
            fit_key=fk,
            is_t1_copy=False,
        )
        for dig, (seed, fk) in sorted(by_digest.items())
    ]


def _unpack_panel_key(item: _PanelKeyItem) -> tuple[str, int, lgr.FitKey]:
    if len(item) == 3:
        tier, seed, fk = item
        return str(tier), int(seed), fk
    seed, fk = item
    return "A3", int(seed), fk


@dataclass(frozen=True, slots=True)
class _DigestSpec:
    n_test: int
    fit_config: Mapping[str, object] | None
    skip_digests: frozenset[str] = frozenset()


def _build_panel_entries(
    panel: PanelPlacement,
    keys: Sequence[_PanelKeyItem],
    off_class_copies: Sequence[tuple[int, lgr.FitKey]],
    dspec: _DigestSpec,
) -> list[AssignmentEntry]:
    gen = panel.generator
    cls = panel.machine_class
    by_digest: dict[str, tuple[str, int, lgr.FitKey, bool]] = {}
    for item in keys:
        tier, seed, fk = _unpack_panel_key(item)
        if fk.generator != gen:
            raise FleetError(
                f"cross-generator key in panel {gen!r}: fit key carries generator={fk.generator!r}"
            )
        dig = execution_digest(seed, fk, cls, n_test=dspec.n_test, fit_config=dspec.fit_config)
        if dig in dspec.skip_digests:
            continue
        if dig in by_digest:
            raise FleetError(f"duplicate panel key digest in {gen!r}: {dig}")
        by_digest[dig] = (tier, seed, fk, False)

    for seed, fk in off_class_copies:
        if fk.generator != gen:
            raise FleetError(
                f"cross-generator T1 copy in panel {gen!r}: got generator={fk.generator!r}"
            )
        dig = execution_digest(seed, fk, cls, n_test=dspec.n_test, fit_config=dspec.fit_config)
        if dig in dspec.skip_digests:
            continue
        if dig in by_digest:
            raise FleetError(f"off-class T1 copy collides with panel key in {gen!r}: {dig}")
        by_digest[dig] = ("T2a", int(seed), fk, True)

    out: list[AssignmentEntry] = []
    for idx, (dig, (tier, seed, fk, is_copy)) in enumerate(sorted(by_digest.items())):
        box_idx = idx % panel.box_count
        out.append(
            AssignmentEntry(
                key_digest=dig,
                generator=gen,
                machine_class=cls,
                box_index=box_idx,
                box_id=f"{gen}:{box_idx}",
                tier=tier,
                seed=seed,
                fit_key=fk,
                is_t1_copy=is_copy,
            )
        )
    return out


def build_assignment_table_from_keys(
    placement: FleetPlacement,
    panel_keys: Mapping[str, Sequence[_PanelKeyItem]],
    **kwargs: Unpack[_BuildTableOpts],
) -> AssignmentTable:
    """Build and seal a static assignment table from explicit T1 and per-panel execution keys."""
    t1_keys = kwargs.get("t1_keys", ())
    reads_map = kwargs.get("t1_reads_by_gen") or {}
    run_id = str(kwargs.get("run_id", "run-0"))
    assignment_rev = int(kwargs.get("assignment_revision", 1))
    a4_imports = kwargs.get("a4_imports")
    n_test = int(kwargs.get("n_test", DEFAULT_N_TEST))
    fit_config = kwargs.get("fit_config")

    entries: list[AssignmentEntry] = _build_t1_whole_entries(
        placement, t1_keys, n_test=n_test, fit_config=fit_config
    )
    for gen in lgr.A3_GENERATORS:
        panel = placement.panels[gen]
        copies = () if panel.machine_class == placement.t1_class else reads_map.get(gen, ())
        skip = (
            a4_imports.digests
            if (a4_imports is not None and panel.machine_class == a4_imports.machine_class)
            else frozenset()
        )
        entries.extend(
            _build_panel_entries(
                panel,
                panel_keys.get(gen, ()),
                copies,
                _DigestSpec(n_test, fit_config, skip),
            )
        )

    digest_to_box, box_to_digests, table_sha = validate_assignment_entries(entries)
    return AssignmentTable(
        placement=placement,
        entries=tuple(entries),
        digest_to_box=digest_to_box,
        box_to_digests=box_to_digests,
        table_sha256=table_sha,
        run_id=run_id,
        assignment_revision=assignment_rev,
        a4_imports_sha256=None if a4_imports is None else a4_imports.imports_sha256,
    )


def save_assignment_table(table: AssignmentTable, path: Path) -> Path:
    """Serialize a sealed ``AssignmentTable`` to JSON with its ``table_sha256``."""
    out = Path(path)
    payload: dict[str, object] = {
        "schema_version": "fleet-assignment-v1",
        "run_id": table.run_id,
        "assignment_revision": table.assignment_revision,
        "table_sha256": table.table_sha256,
        "a4_imports_sha256": table.a4_imports_sha256,
        "placement": {
            "t1_class": table.placement.t1_class,
            "t1_panel": table.placement.t1_panel,
            "panels": {
                gen: {
                    "machine_class": table.placement.panels[gen].machine_class,
                    "box_count": table.placement.panels[gen].box_count,
                }
                for gen in lgr.A3_GENERATORS
            },
        },
        "entries": [
            {
                "key_digest": e.key_digest,
                "generator": e.generator,
                "machine_class": e.machine_class,
                "box_index": e.box_index,
                "box_id": e.box_id,
                "tier": e.tier,
                "seed": int(e.seed),
                "is_t1_copy": e.is_t1_copy,
                "fit_key": [
                    e.fit_key.sample_size,
                    e.fit_key.generator,
                    e.fit_key.regime,
                    e.fit_key.kind,
                    e.fit_key.model_cfg,
                    e.fit_key.edge_token,
                    e.fit_key.draw,
                    e.fit_key.inner_split,
                    e.fit_key.repeat,
                ],
            }
            for e in table.entries
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_assignment_table(path: Path) -> AssignmentTable:
    """Load and authenticate a sealed ``AssignmentTable`` JSON file."""
    ipath = Path(path)
    if not ipath.is_file():
        raise FleetError(f"missing assignment table file: {ipath}")
    data = cast(Mapping[str, object], json.loads(ipath.read_text(encoding="utf-8")))
    raw_pl = cast(Mapping[str, object], data["placement"])
    raw_panels = cast(Mapping[str, Mapping[str, object]], raw_pl["panels"])
    panels = {
        gen: PanelPlacement(
            generator=gen,
            machine_class=str(spec["machine_class"]),
            box_count=int(cast(int, spec["box_count"])),
        )
        for gen, spec in raw_panels.items()
    }
    t1_panel = None if raw_pl.get("t1_panel") is None else str(raw_pl["t1_panel"])
    placement = FleetPlacement(panels=panels, t1_class=str(raw_pl["t1_class"]), t1_panel=t1_panel)
    entries: list[AssignmentEntry] = []
    for item in cast(Sequence[Mapping[str, object]], data.get("entries", ())):
        fk_raw = cast(Sequence[object], item["fit_key"])
        fk = lgr.FitKey(
            int(cast(int, fk_raw[0])),
            str(fk_raw[1]),
            str(fk_raw[2]),
            str(fk_raw[3]),
            str(fk_raw[4]),
            str(fk_raw[5]),
            int(cast(int, fk_raw[6])),
            int(cast(int, fk_raw[7])),
            int(cast(int, fk_raw[8])),
        )
        entries.append(
            AssignmentEntry(
                key_digest=str(item["key_digest"]),
                generator=str(item["generator"]),
                machine_class=str(item["machine_class"]),
                box_index=int(cast(int, item["box_index"])),
                box_id=str(item["box_id"]),
                tier=str(item["tier"]),
                seed=int(cast(int, item["seed"])),
                fit_key=fk,
                is_t1_copy=bool(item.get("is_t1_copy", False)),
            )
        )
    digest_to_box, box_to_digests, table_sha = validate_assignment_entries(entries)
    if table_sha != str(data.get("table_sha256", "")):
        raise FleetError(
            f"assignment table SHA-256 mismatch: {table_sha} != {data.get('table_sha256')!r}"
        )
    a4_sha = None if data.get("a4_imports_sha256") is None else str(data["a4_imports_sha256"])
    return AssignmentTable(
        placement=placement,
        entries=tuple(entries),
        digest_to_box=digest_to_box,
        box_to_digests=box_to_digests,
        table_sha256=table_sha,
        run_id=str(data.get("run_id", "run-0")),
        assignment_revision=int(cast(int, data.get("assignment_revision", 1))),
        a4_imports_sha256=a4_sha,
    )


def _collect_t1_keys() -> tuple[set[lgr.FitKey], set[lgr.FitKey]]:
    t1_exec: set[lgr.FitKey] = set()
    t1_base: set[lgr.FitKey] = set()
    for _, cell in lgr.iter_tier("T1"):
        if cell.kind == "reference_r1":
            continue
        exp = lgr.expand_cell_keys(cell, include_controls=False)
        for key in (*exp.own, *exp.required):
            t1_exec.add(key)
            t1_base.add(key.base_key())
    for gen in lgr.T1_GENERATORS:
        for reg in lgr.REGIMES:
            hk = lgr.FitKey(109, gen, reg, "head", "jnt", "-", 0, -1, 0)
            t1_exec.add(hk)
            t1_base.add(hk)
    return t1_exec, t1_base


def _collect_later_keys() -> set[lgr.FitKey]:
    later_keys: set[lgr.FitKey] = set()
    for tier in ("T2a", "T2b", "T3", "T4a"):
        for _, cell in lgr.iter_tier(tier):
            exp = lgr.expand_cell_keys(cell, include_controls=(cell.kind != "gonly"))
            later_keys.update(k.base_key() for k in exp.all_keys())
    for gen in lgr.A3_GENERATORS:
        prim = lgr.make_levels(G="m") if gen in ("known1hop", "falseedge") else lgr.make_levels(G="c")
        for reg in lgr.REGIMES:
            for lv in (prim, dict(lgr.P11)):
                pair = lgr.cell_fit_keys(lv, gen, reg, sample_size=109)
                if pair is not None:
                    later_keys.update((*pair[0], *pair[1]))
            later_keys.add(lgr.FitKey(109, gen, reg, "head", "jnt", "-", 0, -1, 0))
    return later_keys


@lru_cache(maxsize=1)
def _t1_base_and_later_reads() -> tuple[tuple[lgr.FitKey, ...], Mapping[str, tuple[lgr.FitKey, ...]]]:
    t1_exec, t1_base = _collect_t1_keys()
    shared = t1_base & _collect_later_keys()
    reads_by_gen = {
        gen: tuple(sorted((k for k in shared if k.generator == gen), key=repr))
        for gen in lgr.A3_GENERATORS
    }
    return tuple(sorted(t1_exec, key=repr)), reads_by_gen


def build_t1_assignment_table(
    placement: FleetPlacement,
    *,
    seeds: Sequence[int] = CONFIRM_SEEDS,
    run_id: str = "run-0",
    assignment_revision: int = 1,
) -> AssignmentTable:
    """Assign all 3,400 T1 executions to the T1 box plus off-class T1 copies per off-class panel."""
    t1_exec, reads_by_gen = _t1_base_and_later_reads()
    t1_seeded = [(int(s), fk) for s in seeds for fk in t1_exec]
    copies_seeded = {
        gen: [(int(s), fk) for s in seeds for fk in reads_by_gen[gen]]
        for gen in lgr.A3_GENERATORS
    }
    return build_assignment_table_from_keys(
        placement,
        panel_keys={},
        t1_keys=t1_seeded,
        t1_reads_by_gen=copies_seeded,
        run_id=run_id,
        assignment_revision=assignment_revision,
    )


# ---- Piece 2: Coordinator acceptance, revocation ledger, sealed slice archives, cross-box reads ----

_WHOLE_BOX_TIER = "ALL"
_WHOLE_BOX_SEED = 0


@dataclass(frozen=True, slots=True)
class AcceptanceRecord:
    """Coordinator-recorded acceptance of one pulled archive for ``(run, rev, box, tier, seed)``."""

    run_id: str
    assignment_revision: int
    box_id: str
    tier: str
    seed: int
    archive_sha256: str
    host_key_fingerprint: str


class _AcceptOpts(TypedDict, total=False):
    box_id: str
    tier: str
    seed: int
    host_key_fingerprint: str
    expected_host_key: str | None
    ledger: RevocationLedger | None
    a4_imports: A4ImportSet | None


@dataclass(frozen=True)
class CoordinatorAcceptanceLedger:
    """Append-only coordinator pull/verify/accept ledger (A3 rev 13/14 section 7.2)."""

    records: tuple[AcceptanceRecord, ...] = ()

    def get(
        self, run_id: str, assignment_revision: int, box_id: str, tier: str, seed: int
    ) -> AcceptanceRecord | None:
        for rec in self.records:
            if (
                rec.run_id == run_id
                and rec.assignment_revision == assignment_revision
                and rec.box_id == box_id
                and rec.tier == tier
                and rec.seed == int(seed)
            ):
                return rec
        return None

    def accepted_slices_for_box(
        self, run_id: str, assignment_revision: int, box_id: str
    ) -> tuple[tuple[str, int], ...]:
        return tuple(
            sorted(
                {
                    (rec.tier, rec.seed)
                    for rec in self.records
                    if rec.run_id == run_id
                    and rec.assignment_revision == assignment_revision
                    and rec.box_id == box_id
                    and rec.tier != _WHOLE_BOX_TIER
                }
            )
        )

    def accept_slice(
        self,
        archive_path: Path,
        manifest_path: Path,
        table: AssignmentTable,
        **kwargs: Unpack[_AcceptOpts],
    ) -> CoordinatorAcceptanceLedger:
        """Independently hash a coordinator-pulled archive and record its acceptance."""
        box_id = str(kwargs["box_id"])
        tier = str(kwargs.get("tier", _WHOLE_BOX_TIER))
        seed = int(kwargs.get("seed", _WHOLE_BOX_SEED))
        host_fp = str(kwargs.get("host_key_fingerprint", ""))
        exp_host = kwargs.get("expected_host_key")
        ledger = kwargs.get("ledger") or RevocationLedger()
        a4_imports = kwargs.get("a4_imports")

        if not host_fp.strip():
            raise FleetError(f"coordinator pull for {box_id!r} requires host_key_fingerprint")
        if exp_host is not None and host_fp != exp_host:
            raise FleetError(
                f"host key mismatch pulling {box_id!r}: got {host_fp!r}, expected {exp_host!r}"
            )
        raw_arch = Path(archive_path).read_bytes()
        actual_sha = hashlib.sha256(raw_arch).hexdigest()
        manifest = cast(dict[str, object], json.loads(Path(manifest_path).read_text(encoding="utf-8")))
        if str(manifest.get("archive_sha256", "")) != actual_sha:
            raise FleetError(f"pulled archive SHA-256 mismatch for {box_id!r} ({tier}, seed {seed})")
        if str(manifest.get("run_id", "")) != table.run_id:
            raise FleetError("pulled archive run_id disagrees with assignment table")
        if int(cast(int, manifest.get("assignment_revision", -1))) != table.assignment_revision:
            raise FleetError("pulled archive assignment_revision disagrees with assignment table")
        if str(manifest.get("box_id", "")) != box_id:
            raise FleetError(f"pulled archive box_id {manifest.get('box_id')!r} != {box_id!r}")
        if str(manifest.get("tier", "")) != tier or int(cast(int, manifest.get("seed", -1))) != seed:
            raise FleetError(
                f"pulled archive slice ({manifest.get('tier')!r}, {manifest.get('seed')!r}) "
                f"!= expected ({tier!r}, {seed})"
            )
        expected_class = ledger.expected_class_for_box(table, box_id)
        _validate_slice_manifest(
            manifest,
            _SliceVerifyCtx(table, expected_class, ledger, tier, seed, a4_imports),
        )
        _read_verified_archive_members(Path(archive_path), manifest)

        existing = self.get(table.run_id, table.assignment_revision, box_id, tier, seed)
        if existing is not None:
            if existing.archive_sha256 == actual_sha:
                return self
            raise FleetError(
                f"slice ({box_id!r}, {tier!r}, {seed}) already accepted with digest {existing.archive_sha256}"
            )
        rec = AcceptanceRecord(
            run_id=table.run_id,
            assignment_revision=table.assignment_revision,
            box_id=box_id,
            tier=tier,
            seed=seed,
            archive_sha256=actual_sha,
            host_key_fingerprint=host_fp,
        )
        return CoordinatorAcceptanceLedger((*self.records, rec))


@dataclass(frozen=True)
class RevocationRecord:
    """Append-only revocation transferring one dead box's unaccepted slices to a same-class replacement."""

    revoked_box_id: str
    replacement_box_id: str
    machine_class: str
    replacement_parity_digest: str
    reason: str
    accepted_slices: tuple[tuple[str, int], ...] = ()


class _RevokeKwargs(TypedDict, total=False):
    revoked_box_id: str
    replacement_box_id: str
    machine_class: str
    replacement_parity_digest: str
    reason: str
    acceptance_ledger: CoordinatorAcceptanceLedger | None


@dataclass(frozen=True)
class RevocationLedger:
    """Append-only revocation ledger for dead boxes (preserving coordinator-accepted slices)."""

    records: tuple[RevocationRecord, ...] = ()

    def is_revoked(self, box_id: str) -> bool:
        return any(r.revoked_box_id == box_id for r in self.records)

    def is_revoked_for_slice(self, box_id: str, tier: str, seed: int) -> bool:
        for rec in self.records:
            if rec.revoked_box_id == box_id:
                return (tier, int(seed)) not in rec.accepted_slices
        return False

    def effective_owner(self, orig_box_id: str) -> str:
        cur = orig_box_id
        for rec in self.records:
            if rec.revoked_box_id == cur:
                cur = rec.replacement_box_id
        return cur

    def effective_owner_for_slice(self, orig_box_id: str, tier: str, seed: int) -> str:
        cur = orig_box_id
        target = (tier, int(seed))
        for rec in self.records:
            if rec.revoked_box_id == cur:
                if target in rec.accepted_slices:
                    return cur
                cur = rec.replacement_box_id
        return cur

    def active_boxes(self, table: AssignmentTable) -> set[str]:
        active = set(table.placement.all_box_ids())
        for rec in self.records:
            active.discard(rec.revoked_box_id)
            active.add(rec.replacement_box_id)
        return active

    def expected_class_for_box(self, table: AssignmentTable, box_id: str) -> str:
        for rec in self.records:
            if rec.replacement_box_id == box_id:
                return rec.machine_class
        return table.placement.box_class(box_id)

    def expected_parity_for_box(self, box_id: str) -> str | None:
        for rec in self.records:
            if rec.replacement_box_id == box_id:
                return rec.replacement_parity_digest
        return None

    def expected_keys_for_slice(
        self, table: AssignmentTable, box_id: str, tier: str, seed: int
    ) -> tuple[str, ...]:
        if tier == _WHOLE_BOX_TIER:
            return self.expected_keys_for_box(table, box_id)
        if self.is_revoked_for_slice(box_id, tier, seed):
            raise FleetError(f"box {box_id!r} is revoked for slice ({tier!r}, seed {seed})")
        keys = [
            e.key_digest
            for e in table.entries
            if e.tier == tier
            and e.seed == int(seed)
            and self.effective_owner_for_slice(e.box_id, tier, seed) == box_id
        ]
        return tuple(sorted(keys))

    def expected_keys_for_box(self, table: AssignmentTable, box_id: str) -> tuple[str, ...]:
        if self.is_revoked(box_id):
            raise FleetError(f"box {box_id!r} is revoked")
        keys = [
            e.key_digest
            for e in table.entries
            if self.effective_owner_for_slice(e.box_id, e.tier, e.seed) == box_id
        ]
        return tuple(sorted(keys))

    def revoke(
        self, table: AssignmentTable, **kwargs: Unpack[_RevokeKwargs]
    ) -> RevocationLedger:
        revoked_id = str(kwargs["revoked_box_id"])
        repl_id = str(kwargs["replacement_box_id"])
        m_class = str(kwargs["machine_class"])
        parity_dig = str(kwargs["replacement_parity_digest"])
        reason = str(kwargs["reason"])
        acc_ledger = kwargs.get("acceptance_ledger")
        if not parity_dig.strip():
            raise FleetError("replacement box requires a non-empty parity_receipt_digest")
        if self.is_revoked(revoked_id):
            raise FleetError(f"box {revoked_id!r} is already revoked")
        active = self.active_boxes(table)
        if revoked_id not in active:
            raise FleetError(f"cannot revoke unknown or inactive box {revoked_id!r}")
        if repl_id in active or self.is_revoked(repl_id):
            raise FleetError(f"replacement box_id {repl_id!r} is already in use")
        orig_class = self.expected_class_for_box(table, revoked_id)
        if m_class != orig_class:
            raise FleetError(
                f"replacement box class {m_class!r} != revoked box class {orig_class!r}"
            )
        accepted = (
            ()
            if acc_ledger is None
            else acc_ledger.accepted_slices_for_box(
                table.run_id, table.assignment_revision, revoked_id
            )
        )
        rec = RevocationRecord(revoked_id, repl_id, m_class, parity_dig, reason, accepted)
        return RevocationLedger((*self.records, rec))


@dataclass(frozen=True)
class SealedArchive:
    """Content-addressed tar.gz archive and manifest for one box or slice's committed checkpoints."""

    archive_path: Path
    manifest_path: Path
    archive_sha256: str
    manifest: Mapping[str, object]


class _PackOpts(TypedDict, total=False):
    parity_receipt_digest: str
    ledger: RevocationLedger | None
    a4_imports: A4ImportSet | None


class _ImportOpts(TypedDict, total=False):
    expected_class: str
    acceptance_ledger: CoordinatorAcceptanceLedger
    ledger: RevocationLedger | None
    imported_keys: set[str] | None
    a4_imports: A4ImportSet | None


def _collect_checkpoint_files(
    checkpoint_root: Path, key_digests: Sequence[str]
) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for digest in sorted(key_digests):
        cdir = checkpoint_root / digest[:2] / digest
        if not cdir.is_dir():
            raise FleetError(f"missing committed checkpoint directory for {digest}")
        found = sorted(p for p in cdir.rglob("*") if p.is_file())
        if not found:
            raise FleetError(f"empty checkpoint directory for {digest}")
        for fpath in found:
            rel = fpath.relative_to(checkpoint_root).as_posix()
            files[rel] = fpath.read_bytes()
    return files


def _build_deterministic_targz(files: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tf,
    ):
        for rel in sorted(files):
            raw = files[rel]
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def _verify_keys_owned_and_not_imported(
    table: AssignmentTable,
    box_id: str,
    keys: Sequence[str],
    ledger: RevocationLedger,
    a4_imports: A4ImportSet | None,
) -> None:
    if a4_imports is not None:
        imp_overlap = set(keys) & a4_imports.digests
        if imp_overlap:
            raise FleetError(f"box {box_id!r} archive includes A4-imported key {sorted(imp_overlap)[0]}")
    if not ledger.records:
        for dig in keys:
            assert_box_owns_key(table, box_id, dig)


class _SlicePackOpts(TypedDict, total=False):
    tier: str
    seed: int
    parity_receipt_digest: str
    ledger: RevocationLedger | None
    a4_imports: A4ImportSet | None


@dataclass(frozen=True, slots=True)
class _SliceTarget:
    box_id: str
    tier: str
    seed: int


@dataclass(frozen=True, slots=True)
class _SliceVerifyCtx:
    table: AssignmentTable
    expected_class: str
    ledger: RevocationLedger
    tier: str
    seed: int
    a4_imports: A4ImportSet | None


def _pack_archive_impl(
    target: _SliceTarget,
    checkpoint_root: Path,
    output_dir: Path,
    table: AssignmentTable,
    opts: _SlicePackOpts,
) -> SealedArchive:
    box_id, tier, seed = target.box_id, target.tier, target.seed
    parity_digest = str(opts.get("parity_receipt_digest", ""))
    ledger = opts.get("ledger") or RevocationLedger()
    a4_imports = opts.get("a4_imports")
    if not parity_digest.strip():
        raise FleetError(f"box {box_id!r} cannot seal archive without parity_receipt_digest")
    if ledger.is_revoked_for_slice(box_id, tier, seed) if tier != _WHOLE_BOX_TIER else ledger.is_revoked(box_id):
        raise FleetError(f"revoked box {box_id!r} cannot pack a new archive")
    expected_parity = ledger.expected_parity_for_box(box_id)
    if expected_parity is not None and parity_digest != expected_parity:
        raise FleetError(f"box {box_id!r} parity_receipt_digest mismatches revocation ledger")

    m_class = ledger.expected_class_for_box(table, box_id)
    expected_keys = ledger.expected_keys_for_slice(table, box_id, tier, seed)
    if not expected_keys:
        raise FleetError(f"no assigned keys for ({box_id!r}, {tier!r}, seed {seed})")
    _verify_keys_owned_and_not_imported(table, box_id, expected_keys, ledger, a4_imports)
    files = _collect_checkpoint_files(Path(checkpoint_root), expected_keys)
    archive_bytes = _build_deterministic_targz(files)
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()

    file_hashes = {rel: hashlib.sha256(raw).hexdigest() for rel, raw in sorted(files.items())}
    manifest: dict[str, object] = {
        "run_id": table.run_id,
        "assignment_revision": table.assignment_revision,
        "box_id": box_id,
        "tier": tier,
        "seed": int(seed),
        "machine_class": m_class,
        "parity_receipt_digest": parity_digest,
        "table_sha256": table.table_sha256,
        "archive_sha256": archive_sha,
        "key_digests": list(expected_keys),
        "files": file_hashes,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arch_path = out_dir / f"{archive_sha}.tar.gz"
    man_path = out_dir / f"{archive_sha}.manifest.json"
    arch_path.write_bytes(archive_bytes)
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return SealedArchive(arch_path, man_path, archive_sha, manifest)


def pack_slice_archive(
    box_id: str,
    checkpoint_root: Path,
    output_dir: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_SlicePackOpts],
) -> SealedArchive:
    """Pack one ``(box_id, tier, seed)`` slice into a content-addressed archive with manifest."""
    tier = str(kwargs["tier"])
    seed = int(kwargs["seed"])
    if tier == _WHOLE_BOX_TIER:
        raise FleetError(f"invalid slice tier: {tier!r}")
    return _pack_archive_impl(
        _SliceTarget(box_id, tier, seed), checkpoint_root, output_dir, table, kwargs
    )


def pack_box_archive(
    box_id: str,
    checkpoint_root: Path,
    output_dir: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_PackOpts],
) -> SealedArchive:
    """Pack a box's committed checkpoints into a content-addressed archive with manifest."""
    slice_opts: _SlicePackOpts = {
        "parity_receipt_digest": str(kwargs.get("parity_receipt_digest", "")),
        "ledger": kwargs.get("ledger"),
        "a4_imports": kwargs.get("a4_imports"),
    }
    return _pack_archive_impl(
        _SliceTarget(box_id, _WHOLE_BOX_TIER, _WHOLE_BOX_SEED),
        checkpoint_root,
        output_dir,
        table,
        slice_opts,
    )


def _check_slice_metadata(
    manifest: Mapping[str, object], box_id: str, ctx: _SliceVerifyCtx
) -> None:
    if (
        ctx.ledger.is_revoked_for_slice(box_id, ctx.tier, ctx.seed)
        if ctx.tier != _WHOLE_BOX_TIER
        else ctx.ledger.is_revoked(box_id)
    ):
        raise FleetError(f"refusing archive from revoked box {box_id!r}")
    if (
        str(manifest.get("run_id", "")) != ctx.table.run_id
        or int(cast(int, manifest.get("assignment_revision", -1))) != ctx.table.assignment_revision
        or str(manifest.get("table_sha256", "")) != ctx.table.table_sha256
    ):
        raise FleetError("archive run/table binding disagrees with sealed assignment table")
    parity_dig = str(manifest.get("parity_receipt_digest", ""))
    if not parity_dig.strip():
        raise FleetError(f"archive for {box_id!r} missing parity_receipt_digest")
    req_parity = ctx.ledger.expected_parity_for_box(box_id)
    if req_parity is not None and parity_dig != req_parity:
        raise FleetError(f"archive parity_receipt_digest mismatches ledger for {box_id!r}")


def _validate_slice_manifest(
    manifest: Mapping[str, object],
    ctx: _SliceVerifyCtx,
) -> tuple[str, tuple[str, ...]]:
    box_id = str(manifest.get("box_id", ""))
    _check_slice_metadata(manifest, box_id, ctx)
    m_class = str(manifest.get("machine_class", ""))
    owner_class = ctx.ledger.expected_class_for_box(ctx.table, box_id)
    if m_class != ctx.expected_class or m_class != owner_class:
        raise FleetError(
            f"archive machine_class {m_class!r} disagrees with expected {ctx.expected_class!r}"
        )
    expected_keys = ctx.ledger.expected_keys_for_slice(ctx.table, box_id, ctx.tier, ctx.seed)
    claimed_keys = tuple(str(k) for k in cast(Sequence[object], manifest.get("key_digests", ())))
    if ctx.a4_imports is not None:
        imp_bad = set(claimed_keys) & ctx.a4_imports.digests
        if imp_bad:
            raise FleetError(f"archive for {box_id!r} includes A4-imported key {sorted(imp_bad)[0]}")
    if len(claimed_keys) != len(set(claimed_keys)) or set(claimed_keys) != set(expected_keys):
        raise FleetError(f"archive key_digests do not match assignment for box {box_id!r}")
    return box_id, expected_keys


def _read_verified_archive_members(
    archive_path: Path, manifest: Mapping[str, object]
) -> dict[str, bytes]:
    raw_bytes = archive_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != str(manifest.get("archive_sha256", "")):
        raise FleetError(f"archive SHA-256 mismatch for {archive_path.name}")
    expected_files = cast(Mapping[str, str], manifest.get("files", {}))
    extracted: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    raise FleetError(f"unexpected non-file member in archive: {member.name!r}")
                rel_path = Path(member.name)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    raise FleetError(f"unsafe archive member path: {member.name!r}")
                handle = tf.extractfile(member)
                if handle is None:
                    raise FleetError(f"unreadable archive member: {member.name!r}")
                data = handle.read()
                if hashlib.sha256(data).hexdigest() != expected_files.get(member.name):
                    raise FleetError(f"file SHA-256 mismatch inside archive for {member.name!r}")
                extracted[member.name] = data
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise FleetError(f"corrupt archive {archive_path.name}: {exc}") from exc
    if set(extracted) != set(expected_files):
        raise FleetError("archive member list does not match manifest files")
    return extracted


def _stage_and_commit_checkpoints(
    dest_root: Path, key_digests: Sequence[str], extracted: Mapping[str, bytes]
) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    by_digest: dict[str, list[tuple[str, bytes]]] = {d: [] for d in key_digests}
    for rel, data in extracted.items():
        parts = Path(rel).parts
        if len(parts) < 3 or parts[1] not in by_digest or parts[0] != parts[1][:2]:
            raise FleetError(f"archive file path outside assigned key directories: {rel!r}")
        by_digest[parts[1]].append((Path(*parts[2:]).as_posix(), data))

    for digest, items in by_digest.items():
        if not items:
            raise FleetError(f"no files extracted for key {digest}")
        shard_dir = dest_root / digest[:2]
        shard_dir.mkdir(parents=True, exist_ok=True)
        final_dir = shard_dir / digest
        if final_dir.exists():
            raise FleetError(f"checkpoint {digest} already exists in destination")
        stage_dir = shard_dir / f".stage.{digest}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=False)
        for sub_rel, data in items:
            target = stage_dir / sub_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        stage_dir.rename(final_dir)


def verify_and_import_slice(
    archive_path: Path,
    manifest_path: Path,
    dest_checkpoint_root: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_ImportOpts],
) -> tuple[str, ...]:
    """Verify a coordinator-accepted slice archive and atomically import its checkpoints."""
    expected_class = str(kwargs["expected_class"])
    acc_ledger = kwargs.get("acceptance_ledger")
    if acc_ledger is None:
        raise FleetError("importing any archive requires coordinator acceptance_ledger")
    ledger = kwargs.get("ledger") or RevocationLedger()
    imported_keys = kwargs.get("imported_keys")
    a4_imports = kwargs.get("a4_imports")

    manifest = cast(dict[str, object], json.loads(Path(manifest_path).read_text(encoding="utf-8")))
    box_id = str(manifest.get("box_id", ""))
    tier = str(manifest.get("tier", ""))
    seed = int(cast(int, manifest.get("seed", -1)))
    rec = acc_ledger.get(table.run_id, table.assignment_revision, box_id, tier, seed)
    if rec is None:
        raise FleetError(
            f"refusing unaccepted archive for ({table.run_id!r}, rev {table.assignment_revision}, "
            f"{box_id!r}, {tier!r}, seed {seed}): no coordinator acceptance record"
        )
    actual_sha = hashlib.sha256(Path(archive_path).read_bytes()).hexdigest()
    if actual_sha != rec.archive_sha256:
        raise FleetError(
            f"archive digest {actual_sha} disagrees with coordinator acceptance {rec.archive_sha256}"
        )

    _, expected_keys = _validate_slice_manifest(
        manifest,
        _SliceVerifyCtx(table, expected_class, ledger, tier, seed, a4_imports),
    )
    if imported_keys is not None:
        overlap = set(expected_keys) & imported_keys
        if overlap:
            raise FleetError(
                f"duplicate key import refused across archives: {sorted(overlap)[0]}"
            )
    extracted = _read_verified_archive_members(Path(archive_path), manifest)
    _stage_and_commit_checkpoints(Path(dest_checkpoint_root), expected_keys, extracted)
    if imported_keys is not None:
        imported_keys.update(expected_keys)
    return expected_keys


def verify_and_import_archive(
    archive_path: Path,
    manifest_path: Path,
    dest_checkpoint_root: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_ImportOpts],
) -> tuple[str, ...]:
    """Verify a coordinator-accepted box archive and atomically import its checkpoints."""
    return verify_and_import_slice(
        archive_path, manifest_path, dest_checkpoint_root, table, **kwargs
    )


def publishable_seeds_for_tier(
    table: AssignmentTable,
    tier: str,
    acceptance_ledger: CoordinatorAcceptanceLedger,
    *,
    ledger: RevocationLedger | None = None,
    seeds: Sequence[int] = CONFIRM_SEEDS,
) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    """Return ``(complete_seeds, incomplete_seeds, publication_status)`` for ``tier``."""
    rev = ledger or RevocationLedger()
    complete: list[int] = []
    incomplete: list[int] = []
    for seed in seeds:
        orig_boxes = table.tier_seed_boxes(tier, int(seed))
        if not orig_boxes:
            incomplete.append(int(seed))
            continue
        owners = {rev.effective_owner_for_slice(b, tier, int(seed)) for b in orig_boxes}
        if all(
            acceptance_ledger.get(table.run_id, table.assignment_revision, o, tier, int(seed))
            is not None
            for o in owners
        ):
            complete.append(int(seed))
        else:
            incomplete.append(int(seed))
    total = len(seeds)
    k = len(complete)
    if k == total and total > 0:
        status = "COMPLETE"
    elif k >= 2:
        status = f"INCOMPLETE {k}/{total}"
    elif k == 1:
        status = "insufficient"
    else:
        status = "not_started"
    return tuple(complete), tuple(incomplete), status


@dataclass(frozen=True)
class CrossBoxReadStatus:
    """Result of resolving a reading's cross-box key dependencies."""

    status: str
    waiting_on_boxes: tuple[str, ...]
    checkpoint_dirs: Mapping[str, Path]


class _ReadOpts(TypedDict, total=False):
    imported_boxes: Sequence[str]
    ledger: RevocationLedger | None
    a4_imports: A4ImportSet | None
    a4_checkpoint_root: Path | None


def resolve_cross_box_read(
    required_digests: Sequence[str],
    local_box_id: str,
    local_checkpoint_root: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_ReadOpts],
) -> CrossBoxReadStatus:
    """Return ``pending`` while any remote owner is unsealed; ``ready`` once all are imported."""
    active_ledger = kwargs.get("ledger") or RevocationLedger()
    imported_set = set(kwargs.get("imported_boxes", ()))
    a4_imports = kwargs.get("a4_imports")
    a4_root = kwargs.get("a4_checkpoint_root")
    entry_by_digest = {e.key_digest: e for e in table.entries}

    waiting: set[str] = set()
    for digest in required_digests:
        if a4_imports is not None and digest in a4_imports.digests:
            continue
        entry = entry_by_digest.get(digest)
        if entry is None:
            raise FleetError(f"required key {digest} not found in assignment table")
        owner = active_ledger.effective_owner_for_slice(entry.box_id, entry.tier, entry.seed)
        if owner != local_box_id and owner not in imported_set:
            waiting.add(owner)
    if waiting:
        return CrossBoxReadStatus("pending", tuple(sorted(waiting)), {})

    root = Path(local_checkpoint_root)
    paths: dict[str, Path] = {}
    for digest in required_digests:
        if a4_imports is not None and digest in a4_imports.digests:
            if a4_root is None:
                raise FleetError(f"a4_checkpoint_root required to resolve imported key {digest}")
            paths[digest] = resolve_a4_imported_checkpoint(a4_imports, digest, a4_root)
            continue
        cdir = root / digest[:2] / digest
        if not cdir.is_dir():
            raise FleetError(f"missing verified checkpoint {digest} in {root}")
        paths[digest] = cdir
    return CrossBoxReadStatus("ready", (), paths)


# ---- Piece 3: Per-box schedule pricing and stop conditions (A3 rev 14) ----

S_FIT = 11.0
W_BOX = 192
ETA = 0.9
FITS_PER_BOX_H = W_BOX * ETA / S_FIT * 3600.0
T_PULL = 0.15
T_PARITY = 60.0 * S_FIT / 3600.0
T_BENCH = 240.0 * S_FIT / 3600.0 + 3.0 * S_FIT / 3600.0
T_SEAL = 0.05
T_SLICE = 0.01
T_PULL_ACCEPT = 0.01
T_DECIDE = 0.01
SEEDS_PER_TIER = 10
TIERS_FIT: tuple[str, ...] = ("T2a", "T2b", "T3", "T4a")
T1_EXEC = 3400
T1_MAX_SHARD = 50
BUDGET_LIMIT_USD = 500.0
WALL_MULTIPLIER_LIMIT = 2.0

DEFAULT_PANEL_COUNTS: Mapping[str, Mapping[str, int]] = {
    "known1hop": {
        "T1": 900,
        "T2a": 15540,
        "T2b": 64710,
        "T3": 278280,
        "T4a": 690,
        "total": 360120,
        "t1_keys_read_by_later_tiers": 780,
    },
    "twohop": {
        "T1": 1150,
        "T2a": 80600,
        "T2b": 75600,
        "T3": 284370,
        "T4a": 780,
        "total": 442500,
        "t1_keys_read_by_later_tiers": 1030,
    },
    "falseedge": {
        "T1": 810,
        "T2a": 15540,
        "T2b": 75600,
        "T3": 279270,
        "T4a": 780,
        "total": 372000,
        "t1_keys_read_by_later_tiers": 690,
    },
    "screened": {
        "T1": 510,
        "T2a": 80670,
        "T2b": 205200,
        "T3": 305970,
        "T4a": 810,
        "total": 593160,
        "t1_keys_read_by_later_tiers": 360,
    },
    "nonlin": {
        "T1": 0,
        "T2a": 81030,
        "T2b": 205200,
        "T3": 305970,
        "T4a": 810,
        "total": 593010,
        "t1_keys_read_by_later_tiers": 0,
    },
}

DEFAULT_A4_REUSE_COUNTS: Mapping[str, Mapping[str, int]] = {
    "known1hop": {"T2a": 60, "T2b": 620, "T3": 270, "T4a": 150},
    "twohop": {"T2a": 330, "T2b": 740, "T3": 570, "T4a": 210},
    "falseedge": {"T2a": 60, "T2b": 740, "T3": 300, "T4a": 210},
    "screened": {"T2a": 480, "T2b": 1700, "T3": 1080, "T4a": 210},
    "nonlin": {"T2a": 780, "T2b": 1700, "T3": 1080, "T4a": 210},
}


class StopConditionError(FleetError):
    """Raised when a projected schedule breaches the budget or wall-time stop rule."""


@dataclass(frozen=True)
class ScheduleTiming:
    """Timing and throughput parameters for A3 rev 14 per-box schedule pricing."""

    s_fit: float = S_FIT
    w_box: int = W_BOX
    fits_per_box_h: float = FITS_PER_BOX_H
    t_pull: float = T_PULL
    t_parity: float = T_PARITY
    t_bench: float = T_BENCH
    t_slice: float = T_SLICE
    t_pull_accept: float = T_PULL_ACCEPT
    t_decide: float = T_DECIDE
    t1_exec: int = T1_EXEC
    t1_max_shard: int = T1_MAX_SHARD
    seeds: int = SEEDS_PER_TIER
    t1_barrier: bool = False
    foreground_seal: bool = False
    panel_barrier: bool = True


@dataclass(frozen=True)
class BoxSchedule:
    """Billed schedule for one box."""

    box_id: str
    generator: str
    machine_class: str
    box_index: int
    fits: float
    runs_t1_whole: bool
    includes_t1_copies: bool
    fit_start_h: float
    stop_h: float
    rate_per_h: float
    billed_cost: float


@dataclass(frozen=True)
class ScheduleQuote:
    """Complete per-box cost and wall-time projection for a placement."""

    wall_h: float
    wall_h_precise: float
    cost: int
    cost_exact: float
    under_500: bool
    boxes: int
    per_box: tuple[BoxSchedule, ...]
    panel_walls_h: Mapping[str, float]
    cost_by_class: Mapping[str, float]


def _validate_rates(placement: FleetPlacement, rates: object) -> dict[str, float]:
    if not isinstance(rates, Mapping):
        raise FleetError("rates must be a per-class mapping {machine_class: usd_per_hour}")
    classes = {placement.panels[g].machine_class for g in lgr.A3_GENERATORS}
    missing = sorted(cls for cls in classes if cls not in rates)
    if missing:
        raise FleetError(f"missing hourly rate(s) for machine class(es): {missing}")
    validated: dict[str, float] = {}
    for cls in classes:
        val = float(rates[cls])
        if val <= 0.0:
            raise FleetError(f"hourly rate for class {cls!r} must be positive, got {val}")
        validated[cls] = val
    return validated


def _box_tier_end(start_h: float, fits_box: float, tm: ScheduleTiming, rate: float) -> float:
    t = start_h
    seal_end = start_h
    n_seeds = max(1, tm.seeds)
    per_seed_h = fits_box / n_seeds / rate
    for _ in range(n_seeds):
        t += per_seed_h
        if tm.foreground_seal:
            t += tm.t_slice
            seal_end = t
        else:
            seal_end = max(t, seal_end) + tm.t_slice
    return max(t, seal_end) + tm.t_pull_accept


class _PriceOpts(TypedDict, total=False):
    panel_counts: Mapping[str, Mapping[str, int]] | None
    timing: ScheduleTiming | None
    a4_imports: A4ImportSet | None
    reuse_by_gen_tier: Mapping[str, Mapping[str, int]] | None
    reuse_class: str | None


@dataclass(frozen=True, slots=True)
class _PricePanelCtx:
    placement: FleetPlacement
    rate_map: Mapping[str, float]
    timing: ScheduleTiming
    eff_rate: float
    fixed_h: float
    t1_h: float
    t1_box: str
    reuse_map: Mapping[str, Mapping[str, int]] | None
    reuse_cls: str | None


def _price_panel_boxes(
    gen: str, p_info: Mapping[str, int], ctx: _PricePanelCtx
) -> tuple[list[BoxSchedule], float]:
    panel = ctx.placement.panels[gen]
    cls = panel.machine_class
    off_class = cls != ctx.placement.t1_class
    n_boxes = panel.box_count
    tm = ctx.timing

    starts: list[float] = []
    for b_idx in range(n_boxes):
        t0 = ctx.fixed_h + (ctx.t1_h if tm.t1_barrier else 0.0)
        if f"{gen}:{b_idx}" == ctx.t1_box and not tm.t1_barrier:
            t0 += ctx.t1_h
        starts.append(t0)

    ts = list(starts)
    total_panel_fits = 0.0
    for tier in TIERS_FIT:
        reuse_n = (
            int(ctx.reuse_map.get(gen, {}).get(tier, 0))
            if (ctx.reuse_map is not None and cls == ctx.reuse_cls)
            else 0
        )
        tier_fits = max(0, int(p_info[tier]) - reuse_n)
        if tier == "T2a" and off_class:
            tier_fits += int(p_info["t1_keys_read_by_later_tiers"])
        total_panel_fits += tier_fits
        ends = [_box_tier_end(t, tier_fits / n_boxes, tm, ctx.eff_rate) for t in ts]
        if tm.panel_barrier:
            barrier_end = max(ends) + tm.t_decide
            ts = [barrier_end] * n_boxes
        else:
            ts = [e + tm.t_decide for e in ends]

    boxes: list[BoxSchedule] = []
    for b_idx in range(n_boxes):
        box_id = f"{gen}:{b_idx}"
        runs_t1 = box_id == ctx.t1_box
        stop_h = ts[b_idx]
        boxes.append(
            BoxSchedule(
                box_id=box_id,
                generator=gen,
                machine_class=cls,
                box_index=b_idx,
                fits=(total_panel_fits / n_boxes) + (tm.t1_exec if runs_t1 else 0),
                runs_t1_whole=runs_t1,
                includes_t1_copies=off_class and p_info["t1_keys_read_by_later_tiers"] > 0,
                fit_start_h=round(ctx.fixed_h, 3),
                stop_h=stop_h,
                rate_per_h=ctx.rate_map[cls],
                billed_cost=ctx.rate_map[cls] * stop_h,
            )
        )
    return boxes, max(ts)


def price_schedule(
    placement: FleetPlacement,
    rates: Mapping[str, float],
    **kwargs: Unpack[_PriceOpts],
) -> ScheduleQuote:
    """Price the executable queue box by box on the A3 rev 14 seed-slice schedule."""
    rate_map = _validate_rates(placement, rates)
    raw_counts = kwargs.get("panel_counts")
    counts = DEFAULT_PANEL_COUNTS if raw_counts is None else raw_counts
    raw_tm = kwargs.get("timing")
    tm = ScheduleTiming() if raw_tm is None else raw_tm

    a4_imports = kwargs.get("a4_imports")
    reuse_map = kwargs.get("reuse_by_gen_tier")
    reuse_cls = kwargs.get("reuse_class")
    if a4_imports is not None:
        reuse_map = a4_imports.counts_by_gen_tier
        reuse_cls = a4_imports.machine_class
    elif reuse_map is not None and reuse_cls is None:
        reuse_cls = placement.t1_class

    eff_rate = tm.fits_per_box_h if tm.foreground_seal else tm.fits_per_box_h * (tm.w_box - 1) / tm.w_box
    fixed = tm.t_pull + tm.t_parity + tm.t_bench
    t1_h = (
        0.0
        if (tm.t1_exec == 0 and tm.t1_max_shard == 0)
        else max(tm.t1_exec / eff_rate, tm.t1_max_shard * tm.s_fit / 3600.0)
        + tm.t_slice
        + tm.t_pull_accept
        + tm.t_decide
    )
    ctx = _PricePanelCtx(
        placement, rate_map, tm, eff_rate, fixed, t1_h, placement.t1_box_id(), reuse_map, reuse_cls
    )
    per_box: list[BoxSchedule] = []
    panel_walls: dict[str, float] = {}
    cost_by_class: dict[str, float] = {}
    for gen in lgr.A3_GENERATORS:
        gen_boxes, p_wall = _price_panel_boxes(gen, counts[gen], ctx)
        panel_walls[gen] = p_wall
        for box in gen_boxes:
            cost_by_class[box.machine_class] = cost_by_class.get(box.machine_class, 0.0) + box.billed_cost
            per_box.append(box)

    cost_exact = sum(b.billed_cost for b in per_box)
    max_stop = max(b.stop_h for b in per_box)
    return ScheduleQuote(
        wall_h=round(max_stop, 2),
        wall_h_precise=round(max_stop, 3),
        cost=round(cost_exact),
        cost_exact=cost_exact,
        under_500=cost_exact < BUDGET_LIMIT_USD,
        boxes=len(per_box),
        per_box=tuple(per_box),
        panel_walls_h=panel_walls,
        cost_by_class=cost_by_class,
    )


class _StopOpts(TypedDict, total=False):
    planned_panel_walls: Mapping[str, float] | None
    budget_limit: float
    wall_multiplier: float
    log_path: Path | None


def check_stop_conditions(
    quote: ScheduleQuote, **kwargs: Unpack[_StopOpts]
) -> None:
    """Halt and optionally log if unrounded projected cost >= $500 or any panel wall > 2x planned."""
    budget_limit = float(kwargs.get("budget_limit", BUDGET_LIMIT_USD))
    wall_mult = float(kwargs.get("wall_multiplier", WALL_MULTIPLIER_LIMIT))
    planned = kwargs.get("planned_panel_walls")
    log_path = kwargs.get("log_path")

    reasons: list[str] = []
    if quote.cost_exact >= budget_limit:
        reasons.append(
            f"projected unrounded total cost ${quote.cost_exact:.3f} (rounded ${quote.cost}) "
            f"reaches/exceeds budget limit ${budget_limit:.2f}"
        )
    if planned is not None:
        for gen, actual_wall in sorted(quote.panel_walls_h.items()):
            if gen not in planned:
                continue
            limit_h = wall_mult * float(planned[gen])
            if actual_wall > limit_h:
                reasons.append(
                    f"panel {gen!r} projected wall {actual_wall:.4f}h exceeds "
                    f"{wall_mult}x planned wall ({limit_h:.4f}h)"
                )
    if not reasons:
        return
    msg = "; ".join(reasons)
    if log_path is not None:
        lpath = Path(log_path)
        lpath.parent.mkdir(parents=True, exist_ok=True)
        with lpath.open("a", encoding="utf-8") as fh:
            fh.write(f"STOP_CONDITION: {msg}\n")
    raise StopConditionError(msg)


# ---- Piece 4: Authenticated cross-panel verdicts artifact ----

_G_PASS, _G_FAIL, _G_FAILED_FIT, _G_NOT_EVAL, _G_NOT_RUN, _G_NA, _G_INCOMPLETE = (
    "pass",
    "fail",
    "failed_fit",
    "not_evaluable",
    "not_run",
    "not_applicable",
    "incomplete",
)
_VALID_PANEL_RESULTS: frozenset[str] = frozenset({
    _G_PASS,
    _G_FAIL,
    _G_FAILED_FIT,
    _G_NOT_EVAL,
    _G_NOT_RUN,
    _G_NA,
})
_EXPLORATORY_GATES: tuple[str, ...] = ("X-M", "X-S", "X-N")
_LEGACY_GATES: tuple[str, ...] = ("N1", "N2", "L-strong", "H-moderate", "Path", "Bypass")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _check_outside_repo(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(_REPO_ROOT)
    except ValueError:
        return
    raise FleetError(f"refusing to write verdicts inside git worktree: {resolved}")


class _SealPanelOpts(TypedDict, total=False):
    machine_class_id: str
    parity_receipt_sha256: str
    publication_status: str


def seal_panel_gate_bundle(
    bundle_dir: Path,
    tier: str,
    generator: str,
    gate_results: Sequence[Mapping[str, str]],
    **kwargs: Unpack[_SealPanelOpts],
) -> Path:
    """Seal a per-generator panel gate-results bundle for cross-panel verdict aggregation."""
    m_class = str(kwargs.get("machine_class_id", ""))
    parity_sha = str(kwargs.get("parity_receipt_sha256", ""))
    pub_status = str(kwargs.get("publication_status", "COMPLETE"))
    if generator not in lgr.A3_GENERATORS:
        raise FleetError(f"unknown generator: {generator!r}")
    if not m_class.strip() or not parity_sha.strip():
        raise FleetError("panel bundle requires non-empty machine_class_id and parity_receipt_sha256")
    for row in gate_results:
        if row.get("generator") != generator:
            raise FleetError(f"gate row generator {row.get('generator')!r} != bundle {generator!r}")
        if row.get("result") not in _VALID_PANEL_RESULTS:
            raise FleetError(f"invalid panel gate result: {row.get('result')!r}")

    bdir = Path(bundle_dir)
    _check_outside_repo(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    gates_bytes = (json.dumps(list(gate_results), indent=2, sort_keys=True) + "\n").encode("utf-8")
    (bdir / "gate_results.json").write_bytes(gates_bytes)
    manifest = {
        "tier": tier,
        "generator": generator,
        "machine_class_id": m_class,
        "parity_receipt_sha256": parity_sha,
        "publication_status": pub_status,
        "file_sha256": {"gate_results.json": hashlib.sha256(gates_bytes).hexdigest()},
    }
    (bdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bdir


@dataclass(frozen=True)
class _AuthenticatedPanel:
    generator: str
    manifest_sha256: str
    machine_class_id: str
    parity_receipt_sha256: str
    complete: bool
    results_by_cell_gate: Mapping[tuple[str, str], str]


def _verify_panel_files(
    bundle_dir: Path, expected_gen: str, file_hashes: Mapping[str, str]
) -> None:
    if "gate_results.json" not in file_hashes:
        raise FleetError(f"panel bundle {expected_gen!r} manifest does not hash gate_results.json")
    for fname, expected_sha in file_hashes.items():
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise FleetError(f"panel bundle {expected_gen!r} missing file {fname!r}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise FleetError(
                f"panel bundle {expected_gen!r} authentication failed: {fname!r} tampered"
            )


def _parse_panel_gate_rows(bundle_dir: Path, expected_gen: str) -> dict[tuple[str, str], str]:
    raw_rows = cast(
        Sequence[Mapping[str, str]],
        json.loads((bundle_dir / "gate_results.json").read_text(encoding="utf-8")),
    )
    by_cg: dict[tuple[str, str], str] = {}
    for row in raw_rows:
        if row.get("generator") != expected_gen:
            raise FleetError(
                f"panel {expected_gen!r} contains foreign generator {row.get('generator')!r}"
            )
        res = str(row.get("result", ""))
        if res not in _VALID_PANEL_RESULTS:
            raise FleetError(f"invalid panel gate result {res!r} in {expected_gen!r}")
        by_cg[(str(row["cell"]), str(row["gate"]))] = res
    return by_cg


def _authenticate_panel_bundle(tier: str, expected_gen: str, bundle_dir: Path) -> _AuthenticatedPanel:
    bdir = Path(bundle_dir)
    mpath = bdir / "manifest.json"
    if not mpath.is_file():
        raise FleetError(f"missing manifest.json in panel bundle {bdir}")
    manifest_bytes = mpath.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = cast(dict[str, object], json.loads(manifest_bytes.decode("utf-8")))

    if str(manifest.get("tier", "")) != tier:
        raise FleetError(f"panel bundle tier {manifest.get('tier')!r} != expected {tier!r}")
    if str(manifest.get("generator", "")) != expected_gen:
        raise FleetError(
            f"panel bundle generator {manifest.get('generator')!r} != expected {expected_gen!r}"
        )
    m_class = str(manifest.get("machine_class_id", ""))
    parity_sha = str(manifest.get("parity_receipt_sha256", ""))
    if not m_class.strip() or not parity_sha.strip():
        raise FleetError(f"panel bundle {expected_gen!r} missing machine_class_id or parity digest")

    file_hashes = cast(Mapping[str, str], manifest.get("file_sha256", {}))
    _verify_panel_files(bdir, expected_gen, file_hashes)
    by_cg = _parse_panel_gate_rows(bdir, expected_gen)
    return _AuthenticatedPanel(
        generator=expected_gen,
        manifest_sha256=manifest_sha,
        machine_class_id=m_class,
        parity_receipt_sha256=parity_sha,
        complete=(str(manifest.get("publication_status", "")) == "COMPLETE"),
        results_by_cell_gate=by_cg,
    )


def _combine_panel_gate(
    cell_id: str,
    gate: str,
    applicable_gens: Sequence[str],
    verified: Mapping[str, _AuthenticatedPanel],
) -> str:
    outcomes: list[str] = []
    has_missing_or_incomplete = False
    for gen in applicable_gens:
        panel = verified.get(gen)
        if panel is None or not panel.complete:
            has_missing_or_incomplete = True
            continue
        val = panel.results_by_cell_gate.get((cell_id, gate))
        if val is None or val == _G_NOT_EVAL:
            has_missing_or_incomplete = True
            continue
        outcomes.append(val)

    if any(v in (_G_FAIL, _G_FAILED_FIT) for v in outcomes):
        return _G_FAIL
    if has_missing_or_incomplete or not applicable_gens:
        return _G_INCOMPLETE
    if all(v == _G_NA for v in outcomes):
        return _G_NA
    if all(v in (_G_NOT_RUN, _G_NA) for v in outcomes):
        return _G_NOT_RUN
    return _G_PASS if all(v == _G_PASS for v in outcomes) else _G_INCOMPLETE


def _evaluate_cell_verdict(
    cell_id: str,
    applicable_gens: Sequence[str],
    verified: Mapping[str, _AuthenticatedPanel],
) -> dict[str, object]:
    app_sorted = tuple(sorted(set(applicable_gens)))
    present_complete = tuple(
        g for g in app_sorted if g in verified and verified[g].complete
    )
    missing_gens = tuple(g for g in app_sorted if g not in present_complete)

    exp_gates = {
        g: _combine_panel_gate(cell_id, g, app_sorted, verified) for g in _EXPLORATORY_GATES
    }
    leg_gates = {
        g: _combine_panel_gate(cell_id, g, app_sorted, verified) for g in _LEGACY_GATES
    }
    exact_set = len(missing_gens) == 0 and len(app_sorted) > 0
    supported = exact_set and all(exp_gates[g] == _G_PASS for g in _EXPLORATORY_GATES)
    if not exact_set or any(exp_gates[g] == _G_INCOMPLETE for g in _EXPLORATORY_GATES):
        status = _G_INCOMPLETE
    elif supported:
        status = "supported"
    else:
        status = "not_supported"
    return {
        "cell": cell_id,
        "applicable_generators": list(app_sorted),
        "missing_generators": list(missing_gens),
        "exploratory_gates": exp_gates,
        "legacy_gates": leg_gates,
        "exploratory_supported": supported,
        "legacy_candidate": False,
        "status": status,
    }


@dataclass(frozen=True)
class TierVerdictsArtifact:
    """Sealed cross-panel verdicts artifact for one tier."""

    output_dir: Path
    verdicts: Mapping[str, dict[str, object]]
    manifest: Mapping[str, object]


def read_recorded_fleet_confirm_seeds(run_manifest_path: Path) -> tuple[int, ...]:
    """Read the single recorded ``fleet_confirm_seeds`` block from ``run_manifest.json``."""
    mpath = Path(run_manifest_path)
    if not mpath.is_file():
        raise FleetError(f"missing run manifest: {mpath}")
    data = cast(Mapping[str, object], json.loads(mpath.read_text(encoding="utf-8")))
    raw = data.get("fleet_confirm_seeds")
    if not isinstance(raw, list) or not raw:
        raise FleetError("run manifest does not record fleet_confirm_seeds")
    seeds = tuple(int(s) for s in raw)
    if seeds != FLEET_CONFIRM_SEEDS:
        raise FleetError(
            f"recorded fleet_confirm_seeds {seeds} disagrees with expected {FLEET_CONFIRM_SEEDS}"
        )
    return seeds


class _VerdictsOpts(TypedDict, total=False):
    cell_applicability: Mapping[str, Sequence[str]]
    run_manifest_path: Path | None
    published_seeds: Sequence[int] | None


def publish_tier_verdicts(
    tier: str,
    panel_bundles: Mapping[str, Path],
    output_dir: Path,
    **kwargs: Unpack[_VerdictsOpts],
) -> TierVerdictsArtifact:
    """Re-hash every panel bundle, combine booleans cross-panel, and seal verdicts artifact."""
    cell_applicability = kwargs["cell_applicability"]
    run_manifest_path = kwargs.get("run_manifest_path")
    published_seeds = kwargs.get("published_seeds")
    out_dir = Path(output_dir)
    _check_outside_repo(out_dir)

    recorded_fcs: tuple[int, ...] | None = None
    if run_manifest_path is not None:
        recorded_fcs = read_recorded_fleet_confirm_seeds(run_manifest_path)
        if published_seeds is None or tuple(int(s) for s in published_seeds) != recorded_fcs:
            raise FleetError(
                f"verdict published_seeds {published_seeds!r} != recorded fleet_confirm_seeds {recorded_fcs}"
            )

    verified: dict[str, _AuthenticatedPanel] = {}
    for gen, bdir in sorted(panel_bundles.items()):
        verified[gen] = _authenticate_panel_bundle(tier, gen, Path(bdir))

    verdicts = {
        cell_id: _evaluate_cell_verdict(cell_id, cell_applicability[cell_id], verified)
        for cell_id in sorted(cell_applicability)
    }
    verdicts_bytes = (json.dumps(verdicts, indent=2, sort_keys=True) + "\n").encode("utf-8")
    verdicts_sha = hashlib.sha256(verdicts_bytes).hexdigest()

    expected_gens = sorted({g for gens in cell_applicability.values() for g in gens})
    manifest: dict[str, object] = {
        "tier": tier,
        "expected_generators": expected_gens,
        "verified_generators": sorted(verified),
        "verdicts_sha256": verdicts_sha,
        "fleet_confirm_seeds": None if recorded_fcs is None else list(recorded_fcs),
        "panels": {
            gen: {
                "manifest_sha256": p.manifest_sha256,
                "machine_class_id": p.machine_class_id,
                "parity_receipt_sha256": p.parity_receipt_sha256,
                "complete": p.complete,
            }
            for gen, p in sorted(verified.items())
        },
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.parent / f".stage.{out_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=False)
    (stage_dir / "verdicts.json").write_bytes(verdicts_bytes)
    (stage_dir / "verdicts_manifest.json").write_bytes(manifest_bytes)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    stage_dir.rename(out_dir)
    return TierVerdictsArtifact(out_dir, verdicts, manifest)


# ---- Piece 5: Offline plan CLI ----


@dataclass(frozen=True)
class PlacementFileConfig:
    """Parsed placement JSON configuration for offline fleet planning."""

    placement: FleetPlacement
    rates: Mapping[str, float]
    planned_panel_walls: Mapping[str, float] | None
    budget_limit: float


def load_placement_file(path: Path) -> PlacementFileConfig:
    """Load and validate a fleet placement JSON file."""
    raw = cast(dict[str, object], json.loads(Path(path).read_text(encoding="utf-8")))
    raw_panels = cast(Mapping[str, Mapping[str, object]], raw["panels"])
    panels = {
        gen: PanelPlacement(
            generator=gen,
            machine_class=str(spec["machine_class"]),
            box_count=int(cast(int, spec["box_count"])),
        )
        for gen, spec in raw_panels.items()
    }
    t1_panel = None if raw.get("t1_panel") is None else str(raw["t1_panel"])
    placement = FleetPlacement(panels=panels, t1_class=str(raw["t1_class"]), t1_panel=t1_panel)
    raw_rates = cast(Mapping[str, object], raw["rates"])
    rates = {str(k): float(cast(float | int, v)) for k, v in raw_rates.items()}
    raw_walls = raw.get("planned_panel_walls")
    planned_walls = (
        None
        if raw_walls is None
        else {
            str(k): float(cast(float | int, v))
            for k, v in cast(Mapping[str, object], raw_walls).items()
        }
    )
    budget = float(cast(float | int, raw.get("budget_limit", BUDGET_LIMIT_USD)))
    return PlacementFileConfig(placement, rates, planned_walls, budget)


def _panel_wait_archives(
    placement: FleetPlacement, gen: str, panel_counts: Mapping[str, Mapping[str, int]]
) -> list[str]:
    panel = placement.panels[gen]
    waits = [f"{gen}:{idx}" for idx in range(panel.box_count)]
    t1_box = placement.t1_box_id()
    reads_t1 = panel_counts[gen]["t1_keys_read_by_later_tiers"] > 0
    if panel.machine_class == placement.t1_class and reads_t1 and t1_box not in waits:
        waits.append(t1_box)
    return waits


def _box_command_line(
    box: BoxSchedule,
    _box_count: int,
    *,
    assignment_table_path: str = "$ABACUS_ASSIGNMENT_TABLE",
    work_dir: str | None = None,
    seeds_arg: str = "confirm",
) -> str:
    out_dir = (
        f"$ABACUS_FLEET_WORK/{box.machine_class}/{box.generator}/box_{box.box_index}"
        if work_dir is None
        else work_dir
    )
    tiers = ("T1", *TIERS_FIT) if box.runs_t1_whole else TIERS_FIT
    cmds = [
        "python scripts/diagnostics/lg_experiment.py --experiment run "
        f"--tier {tier} --seeds {seeds_arg} --box-id {box.box_id} "
        f"--assignment-table {assignment_table_path} --out {out_dir}"
        for tier in tiers
    ]
    return " && ".join(cmds)


class _PlanOpts(TypedDict, total=False):
    planned_panel_walls: Mapping[str, float] | None
    budget_limit: float
    panel_counts: Mapping[str, Mapping[str, int]] | None
    timing: ScheduleTiming | None
    a4_imports: A4ImportSet | None
    reuse_by_gen_tier: Mapping[str, Mapping[str, int]] | None
    reuse_class: str | None
    assignment_table_path: str | None


def build_fleet_plan(
    placement: FleetPlacement,
    rates: Mapping[str, float],
    **kwargs: Unpack[_PlanOpts],
) -> dict[str, object]:
    """Produce offline per-box commands, archive waits, and stop-checked pricing."""
    panel_counts = kwargs.get("panel_counts") or DEFAULT_PANEL_COUNTS
    quote = price_schedule(
        placement,
        rates,
        panel_counts=panel_counts,
        timing=kwargs.get("timing"),
        a4_imports=kwargs.get("a4_imports"),
        reuse_by_gen_tier=kwargs.get("reuse_by_gen_tier"),
        reuse_class=kwargs.get("reuse_class"),
    )
    stop_ok = True
    stop_reason: str | None = None
    try:
        check_stop_conditions(
            quote,
            planned_panel_walls=kwargs.get("planned_panel_walls"),
            budget_limit=float(kwargs.get("budget_limit", BUDGET_LIMIT_USD)),
        )
    except StopConditionError as exc:
        stop_ok = False
        stop_reason = str(exc)

    panel_publishers: dict[str, dict[str, object]] = {}
    for gen in lgr.A3_GENERATORS:
        waits = _panel_wait_archives(placement, gen, panel_counts)
        panel_publishers[gen] = {
            "machine_class": placement.panels[gen].machine_class,
            "wait_for_archives": waits,
        }

    assign_path = kwargs.get("assignment_table_path") or "$ABACUS_ASSIGNMENT_TABLE"
    per_box_rows: list[dict[str, object]] = []
    for box in quote.per_box:
        n_g = placement.panels[box.generator].box_count
        peer_waits = [
            w for w in panel_publishers[box.generator]["wait_for_archives"] if w != box.box_id
        ]
        per_box_rows.append({
            "box_id": box.box_id,
            "generator": box.generator,
            "machine_class": box.machine_class,
            "box_index": box.box_index,
            "box_count": n_g,
            "key_partition": f"digest_idx % {n_g} == {box.box_index}",
            "runs_t1_whole": box.runs_t1_whole,
            "includes_t1_copies": box.includes_t1_copies,
            "fit_start_h": box.fit_start_h,
            "stop_h": round(box.stop_h, 3),
            "billed_cost": round(box.billed_cost, 2),
            "wait_for_archives": peer_waits,
            "command": _box_command_line(box, n_g, assignment_table_path=assign_path),
        })

    return {
        "t1_class": placement.t1_class,
        "t1_box_id": placement.t1_box_id(),
        "boxes": quote.boxes,
        "wall_h": quote.wall_h,
        "wall_h_precise": quote.wall_h_precise,
        "cost": quote.cost,
        "cost_exact": round(quote.cost_exact, 2),
        "cost_unrounded": quote.cost_exact,
        "under_500": quote.under_500,
        "panel_walls_h": {k: round(v, 3) for k, v in quote.panel_walls_h.items()},
        "cost_by_class": {k: round(v, 2) for k, v in sorted(quote.cost_by_class.items())},
        "stop_ok": stop_ok,
        "stop_reason": stop_reason,
        "panel_publishers": panel_publishers,
        "per_box": per_box_rows,
    }


def _format_fleet_plan_text(plan: Mapping[str, object]) -> str:
    lines = [
        f"Fleet plan: {plan['boxes']} boxes | wall {plan['wall_h']} h | cost ${plan['cost']} "
        f"(exact ${plan['cost_exact']}) | T1 box {plan['t1_box_id']} ({plan['t1_class']})",
        f"Stop check: {'OK' if plan['stop_ok'] else 'HALT - ' + str(plan['stop_reason'])}",
    ]
    for row in cast(Sequence[Mapping[str, object]], plan["per_box"]):
        waits = ",".join(cast(Sequence[str], row["wait_for_archives"])) or "none"
        lines.append(
            f"  {row['box_id']} [{row['machine_class']}] stop={row['stop_h']}h "
            f"(${row['billed_cost']}) waits=[{waits}] :: {row['command']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Offline fleet CLI entrypoint."""
    parser = argparse.ArgumentParser(prog="lg_fleet", description="Amendment A3 offline fleet CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="Print per-box commands, waits, and cost/wall projection")
    p_plan.add_argument("--placement", required=True, type=Path, help="Path to placement JSON")
    p_plan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "plan":
        cfg = load_placement_file(args.placement)
        plan = build_fleet_plan(
            cfg.placement,
            cfg.rates,
            planned_panel_walls=cfg.planned_panel_walls,
            budget_limit=cfg.budget_limit,
        )
        if args.as_json:
            sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        else:
            sys.stdout.write(_format_fleet_plan_text(plan) + "\n")
        return 0 if plan["stop_ok"] else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
