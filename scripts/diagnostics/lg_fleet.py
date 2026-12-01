"""Multi-box fleet layer for Amendment A3 (placement, archives, pricing, verdicts, plan CLI).

Pure stdlib + lg_registry; never contacts cloud APIs, stores credentials, or imports model code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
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
