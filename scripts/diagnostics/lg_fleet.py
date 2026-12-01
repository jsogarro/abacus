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


def execution_digest(seed: int, fit_key: lgr.FitKey, machine_class: str) -> str:
    """SHA-256 of execution identity ``(seed, fit_key, repeat)`` plus ``machine_class``."""
    payload = [
        int(seed),
        fit_key.sample_size,
        fit_key.generator,
        fit_key.regime,
        fit_key.kind,
        fit_key.model_cfg,
        fit_key.edge_token,
        fit_key.draw,
        fit_key.inner_split,
        fit_key.repeat,
        machine_class,
    ]
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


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
        (e.key_digest, e.box_id, e.machine_class, e.generator, e.tier, e.is_t1_copy)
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


def _build_t1_whole_entries(
    placement: FleetPlacement,
    t1_keys: Sequence[tuple[int, lgr.FitKey]],
) -> list[AssignmentEntry]:
    t1_box = placement.t1_box_id()
    t1_cls = placement.t1_class
    by_digest: dict[str, tuple[int, lgr.FitKey]] = {}
    for seed, fk in t1_keys:
        if fk.generator not in lgr.T1_GENERATORS:
            raise FleetError(f"T1 execution key has non-T1 generator {fk.generator!r}")
        dig = execution_digest(seed, fk, t1_cls)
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


def _build_panel_entries(
    panel: PanelPlacement,
    keys: Sequence[tuple[int, lgr.FitKey]],
    off_class_copies: Sequence[tuple[int, lgr.FitKey]],
) -> list[AssignmentEntry]:
    gen = panel.generator
    cls = panel.machine_class
    by_digest: dict[str, tuple[int, lgr.FitKey, bool]] = {}
    for seed, fk in keys:
        if fk.generator != gen:
            raise FleetError(
                f"cross-generator key in panel {gen!r}: fit key carries generator={fk.generator!r}"
            )
        dig = execution_digest(seed, fk, cls)
        if dig in by_digest:
            raise FleetError(f"duplicate panel key digest in {gen!r}: {dig}")
        by_digest[dig] = (int(seed), fk, False)

    for seed, fk in off_class_copies:
        if fk.generator != gen:
            raise FleetError(
                f"cross-generator T1 copy in panel {gen!r}: got generator={fk.generator!r}"
            )
        dig = execution_digest(seed, fk, cls)
        if dig in by_digest:
            raise FleetError(f"off-class T1 copy collides with panel key in {gen!r}: {dig}")
        by_digest[dig] = (int(seed), fk, True)

    out: list[AssignmentEntry] = []
    for idx, (dig, (seed, fk, is_copy)) in enumerate(sorted(by_digest.items())):
        box_idx = idx % panel.box_count
        out.append(
            AssignmentEntry(
                key_digest=dig,
                generator=gen,
                machine_class=cls,
                box_index=box_idx,
                box_id=f"{gen}:{box_idx}",
                tier="T1" if is_copy else "A3",
                seed=seed,
                fit_key=fk,
                is_t1_copy=is_copy,
            )
        )
    return out


def build_assignment_table_from_keys(
    placement: FleetPlacement,
    panel_keys: Mapping[str, Sequence[tuple[int, lgr.FitKey]]],
    *,
    t1_keys: Sequence[tuple[int, lgr.FitKey]] = (),
    t1_reads_by_gen: Mapping[str, Sequence[tuple[int, lgr.FitKey]]] | None = None,
) -> AssignmentTable:
    """Build and seal a static assignment table from explicit T1 and per-panel execution keys."""
    entries: list[AssignmentEntry] = _build_t1_whole_entries(placement, t1_keys)
    reads_map = t1_reads_by_gen or {}
    for gen in lgr.A3_GENERATORS:
        panel = placement.panels[gen]
        copies = () if panel.machine_class == placement.t1_class else reads_map.get(gen, ())
        entries.extend(_build_panel_entries(panel, panel_keys.get(gen, ()), copies))

    digest_to_box, box_to_digests, table_sha = validate_assignment_entries(entries)
    return AssignmentTable(
        placement=placement,
        entries=tuple(entries),
        digest_to_box=digest_to_box,
        box_to_digests=box_to_digests,
        table_sha256=table_sha,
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
    )


# ---- Piece 2: Revocation ledger, sealed archives, and cross-box read wait ----


@dataclass(frozen=True)
class RevocationRecord:
    """Append-only revocation transferring one dead box's partition to one same-class replacement."""

    revoked_box_id: str
    replacement_box_id: str
    machine_class: str
    replacement_parity_digest: str
    reason: str


class _RevokeKwargs(TypedDict):
    revoked_box_id: str
    replacement_box_id: str
    machine_class: str
    replacement_parity_digest: str
    reason: str


@dataclass(frozen=True)
class RevocationLedger:
    """Append-only revocation ledger for dead boxes."""

    records: tuple[RevocationRecord, ...] = ()

    def is_revoked(self, box_id: str) -> bool:
        return any(r.revoked_box_id == box_id for r in self.records)

    def effective_owner(self, orig_box_id: str) -> str:
        cur = orig_box_id
        for rec in self.records:
            if rec.revoked_box_id == cur:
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

    def expected_keys_for_box(self, table: AssignmentTable, box_id: str) -> tuple[str, ...]:
        if self.is_revoked(box_id):
            raise FleetError(f"box {box_id!r} is revoked")
        keys: list[str] = []
        for orig_box, digests in table.box_to_digests.items():
            if self.effective_owner(orig_box) == box_id:
                keys.extend(digests)
        return tuple(sorted(keys))

    def revoke(
        self, table: AssignmentTable, **kwargs: Unpack[_RevokeKwargs]
    ) -> RevocationLedger:
        revoked_id = kwargs["revoked_box_id"]
        repl_id = kwargs["replacement_box_id"]
        m_class = kwargs["machine_class"]
        parity_dig = kwargs["replacement_parity_digest"]
        reason = kwargs["reason"]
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
        rec = RevocationRecord(revoked_id, repl_id, m_class, parity_dig, reason)
        return RevocationLedger((*self.records, rec))


@dataclass(frozen=True)
class SealedArchive:
    """Content-addressed tar.gz archive and manifest for one box's committed checkpoints."""

    archive_path: Path
    manifest_path: Path
    archive_sha256: str
    manifest: Mapping[str, object]


class _PackOpts(TypedDict, total=False):
    parity_receipt_digest: str
    ledger: RevocationLedger | None


class _ImportOpts(TypedDict, total=False):
    expected_class: str
    ledger: RevocationLedger | None
    imported_keys: set[str] | None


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


def pack_box_archive(
    box_id: str,
    checkpoint_root: Path,
    output_dir: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_PackOpts],
) -> SealedArchive:
    """Pack a box's committed checkpoints into a content-addressed archive with manifest."""
    parity_digest = str(kwargs.get("parity_receipt_digest", ""))
    ledger = kwargs.get("ledger") or RevocationLedger()
    if not parity_digest.strip():
        raise FleetError(f"box {box_id!r} cannot seal archive without parity_receipt_digest")
    if ledger.is_revoked(box_id):
        raise FleetError(f"revoked box {box_id!r} cannot pack a new archive")
    expected_parity = ledger.expected_parity_for_box(box_id)
    if expected_parity is not None and parity_digest != expected_parity:
        raise FleetError(f"box {box_id!r} parity_receipt_digest mismatches revocation ledger")

    m_class = ledger.expected_class_for_box(table, box_id)
    expected_keys = ledger.expected_keys_for_box(table, box_id)
    files = _collect_checkpoint_files(Path(checkpoint_root), expected_keys)
    archive_bytes = _build_deterministic_targz(files)
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()

    file_hashes = {rel: hashlib.sha256(raw).hexdigest() for rel, raw in sorted(files.items())}
    manifest: dict[str, object] = {
        "box_id": box_id,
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


def _validate_archive_manifest(
    manifest: Mapping[str, object],
    table: AssignmentTable,
    expected_class: str,
    ledger: RevocationLedger,
) -> tuple[str, tuple[str, ...]]:
    box_id = str(manifest.get("box_id", ""))
    if ledger.is_revoked(box_id):
        raise FleetError(f"refusing archive from revoked box {box_id!r}")
    if str(manifest.get("table_sha256", "")) != table.table_sha256:
        raise FleetError("archive table_sha256 disagrees with sealed assignment table")
    parity_dig = str(manifest.get("parity_receipt_digest", ""))
    if not parity_dig.strip():
        raise FleetError(f"archive for {box_id!r} missing parity_receipt_digest")
    req_parity = ledger.expected_parity_for_box(box_id)
    if req_parity is not None and parity_dig != req_parity:
        raise FleetError(f"archive parity_receipt_digest mismatches ledger for {box_id!r}")
    m_class = str(manifest.get("machine_class", ""))
    owner_class = ledger.expected_class_for_box(table, box_id)
    if m_class != expected_class or m_class != owner_class:
        raise FleetError(
            f"archive machine_class {m_class!r} disagrees with expected {expected_class!r}"
        )
    expected_keys = ledger.expected_keys_for_box(table, box_id)
    claimed_keys = tuple(str(k) for k in cast(Sequence[object], manifest.get("key_digests", ())))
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


def verify_and_import_archive(
    archive_path: Path,
    manifest_path: Path,
    dest_checkpoint_root: Path,
    table: AssignmentTable,
    **kwargs: Unpack[_ImportOpts],
) -> tuple[str, ...]:
    """Verify a box's sealed archive and atomically import its checkpoints."""
    expected_class = str(kwargs["expected_class"])
    ledger = kwargs.get("ledger") or RevocationLedger()
    imported_keys = kwargs.get("imported_keys")

    manifest = cast(dict[str, object], json.loads(Path(manifest_path).read_text(encoding="utf-8")))
    _, expected_keys = _validate_archive_manifest(manifest, table, expected_class, ledger)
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


@dataclass(frozen=True)
class CrossBoxReadStatus:
    """Result of resolving a reading's cross-box key dependencies."""

    status: str
    waiting_on_boxes: tuple[str, ...]
    checkpoint_dirs: Mapping[str, Path]


class _ReadOpts(TypedDict, total=False):
    imported_boxes: Sequence[str]
    ledger: RevocationLedger | None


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
    waiting: set[str] = set()
    for digest in required_digests:
        orig_owner = table.digest_to_box.get(digest)
        if orig_owner is None:
            raise FleetError(f"required key {digest} not found in assignment table")
        owner = active_ledger.effective_owner(orig_owner)
        if owner != local_box_id and owner not in imported_set:
            waiting.add(owner)
    if waiting:
        return CrossBoxReadStatus("pending", tuple(sorted(waiting)), {})

    root = Path(local_checkpoint_root)
    paths: dict[str, Path] = {}
    for digest in required_digests:
        cdir = root / digest[:2] / digest
        if not cdir.is_dir():
            raise FleetError(f"missing verified checkpoint {digest} in {root}")
        paths[digest] = cdir
    return CrossBoxReadStatus("ready", (), paths)


# ---- Piece 3: Per-box schedule pricing and stop conditions ----

S_FIT = 11.0
W_BOX = 192
ETA = 0.9
FITS_PER_BOX_H = W_BOX * ETA / S_FIT * 3600.0
T_PULL = 0.15
T_PARITY = 60.0 * S_FIT / 3600.0
T_BENCH = 240.0 * S_FIT / 3600.0 + 3.0 * S_FIT / 3600.0
T_SEAL = 0.05
T1_EXEC = 3400
T1_MAX_SHARD = 50
BUDGET_LIMIT_USD = 500.0
WALL_MULTIPLIER_LIMIT = 2.0

DEFAULT_PANEL_COUNTS: Mapping[str, Mapping[str, int]] = {
    "known1hop": {"T1": 900, "total": 360600, "t1_keys_read_by_later_tiers": 780},
    "twohop": {"T1": 1150, "total": 442500, "t1_keys_read_by_later_tiers": 1030},
    "falseedge": {"T1": 810, "total": 372000, "t1_keys_read_by_later_tiers": 690},
    "screened": {"T1": 510, "total": 593160, "t1_keys_read_by_later_tiers": 360},
    "nonlin": {"T1": 0, "total": 593010, "t1_keys_read_by_later_tiers": 0},
}


class StopConditionError(FleetError):
    """Raised when a projected schedule breaches the budget or wall-time stop rule."""


@dataclass(frozen=True)
class ScheduleTiming:
    """Timing and throughput parameters for per-box schedule pricing."""

    s_fit: float = S_FIT
    fits_per_box_h: float = FITS_PER_BOX_H
    t_pull: float = T_PULL
    t_parity: float = T_PARITY
    t_bench: float = T_BENCH
    t_seal: float = T_SEAL
    t1_exec: int = T1_EXEC
    t1_max_shard: int = T1_MAX_SHARD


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
    cost: int
    cost_exact: float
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


def price_schedule(
    placement: FleetPlacement,
    rates: Mapping[str, float],
    *,
    panel_counts: Mapping[str, Mapping[str, int]] | None = None,
    timing: ScheduleTiming | None = None,
) -> ScheduleQuote:
    """Price the executable queue box by box at per-class hourly rates."""
    rate_map = _validate_rates(placement, rates)
    counts = DEFAULT_PANEL_COUNTS if panel_counts is None else panel_counts
    tm = ScheduleTiming() if timing is None else timing

    t1_box = placement.t1_box_id()
    fit_start = tm.t_pull + tm.t_parity + tm.t_bench
    per_box: list[BoxSchedule] = []
    panel_walls: dict[str, float] = {}
    cost_by_class: dict[str, float] = {}

    for gen in lgr.A3_GENERATORS:
        panel = placement.panels[gen]
        p_info = counts[gen]
        cls = panel.machine_class
        off_class = cls != placement.t1_class
        panel_fits = p_info["total"] - p_info["T1"]
        if off_class:
            panel_fits += p_info["t1_keys_read_by_later_tiers"]

        p_max_stop = 0.0
        for b_idx in range(panel.box_count):
            box_id = f"{gen}:{b_idx}"
            runs_t1 = box_id == t1_box
            share = panel_fits / panel.box_count
            fit_h = share / tm.fits_per_box_h
            if runs_t1:
                fit_h = max(
                    fit_h + tm.t1_exec / tm.fits_per_box_h,
                    tm.t1_max_shard * tm.s_fit / 3600.0,
                )
            stop_h = round(fit_start + fit_h + tm.t_seal, 3)
            billed = rate_map[cls] * stop_h
            p_max_stop = max(p_max_stop, stop_h)
            cost_by_class[cls] = cost_by_class.get(cls, 0.0) + billed
            per_box.append(
                BoxSchedule(
                    box_id=box_id,
                    generator=gen,
                    machine_class=cls,
                    box_index=b_idx,
                    fits=share + (tm.t1_exec if runs_t1 else 0),
                    runs_t1_whole=runs_t1,
                    includes_t1_copies=off_class and p_info["t1_keys_read_by_later_tiers"] > 0,
                    fit_start_h=round(fit_start, 3),
                    stop_h=stop_h,
                    rate_per_h=rate_map[cls],
                    billed_cost=billed,
                )
            )
        panel_walls[gen] = p_max_stop

    cost_exact = sum(b.billed_cost for b in per_box)
    wall_h = round(max(b.stop_h for b in per_box), 2)
    return ScheduleQuote(
        wall_h=wall_h,
        cost=round(cost_exact),
        cost_exact=cost_exact,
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
    """Halt and optionally log if projected cost > $500 or any panel wall > 2x planned."""
    budget_limit = float(kwargs.get("budget_limit", BUDGET_LIMIT_USD))
    wall_mult = float(kwargs.get("wall_multiplier", WALL_MULTIPLIER_LIMIT))
    planned = kwargs.get("planned_panel_walls")
    log_path = kwargs.get("log_path")

    reasons: list[str] = []
    if quote.cost_exact > budget_limit or quote.cost > budget_limit:
        reasons.append(
            f"projected total cost ${quote.cost_exact:.2f} (rounded ${quote.cost}) "
            f"exceeds budget limit ${budget_limit:.2f}"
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


def publish_tier_verdicts(
    tier: str,
    panel_bundles: Mapping[str, Path],
    output_dir: Path,
    *,
    cell_applicability: Mapping[str, Sequence[str]],
) -> TierVerdictsArtifact:
    """Re-hash every panel bundle, combine booleans cross-panel, and seal verdicts artifact."""
    out_dir = Path(output_dir)
    _check_outside_repo(out_dir)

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


def _box_command_line(box: BoxSchedule, box_count: int) -> str:
    parts = [
        "python scripts/diagnostics/lg_experiment.py run-panel",
        f"--panel {box.generator}",
        f"--machine-class {box.machine_class}",
        f"--box-index {box.box_index}",
        f"--box-count {box_count}",
        "--tiers T2a,T2b,T3,T4a",
    ]
    if box.runs_t1_whole:
        parts.append("--run-t1-whole")
    if box.includes_t1_copies:
        parts.append("--include-t1-copies")
    return " ".join(parts)


class _PlanOpts(TypedDict, total=False):
    planned_panel_walls: Mapping[str, float] | None
    budget_limit: float
    panel_counts: Mapping[str, Mapping[str, int]] | None
    timing: ScheduleTiming | None


def build_fleet_plan(
    placement: FleetPlacement,
    rates: Mapping[str, float],
    **kwargs: Unpack[_PlanOpts],
) -> dict[str, object]:
    """Produce offline per-box commands, archive waits, and stop-checked pricing."""
    panel_counts = kwargs.get("panel_counts") or DEFAULT_PANEL_COUNTS
    quote = price_schedule(
        placement, rates, panel_counts=panel_counts, timing=kwargs.get("timing")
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
            "stop_h": box.stop_h,
            "billed_cost": round(box.billed_cost, 2),
            "wait_for_archives": peer_waits,
            "command": _box_command_line(box, n_g),
        })

    return {
        "t1_class": placement.t1_class,
        "t1_box_id": placement.t1_box_id(),
        "boxes": quote.boxes,
        "wall_h": quote.wall_h,
        "cost": quote.cost,
        "cost_exact": round(quote.cost_exact, 2),
        "panel_walls_h": dict(quote.panel_walls_h),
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
