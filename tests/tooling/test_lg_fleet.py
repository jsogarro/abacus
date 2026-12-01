"""Tests for the multi-box fleet layer (lg_fleet)."""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[2]
DIAG_DIR = PROJECT / "scripts" / "diagnostics"
if str(DIAG_DIR) not in sys.path:
    sys.path.insert(0, str(DIAG_DIR))

import lg_fleet as lgf  # noqa: E402
import lg_registry as lgr  # noqa: E402


def _make_key(gen: str, regime: str, cfg: str, repeat: int = 0) -> lgr.FitKey:
    return lgr.FitKey(109, gen, regime, "full", cfg, "fold", 0, -1, repeat)


class PlacementAndAssignmentTests(unittest.TestCase):
    """Piece 1: static digest-sorted assignment, uniqueness, panel isolation, T1 placement."""

    def test_lg_fleet_has_no_cloud_or_model_imports(self) -> None:
        src = (DIAG_DIR / "lg_fleet.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        allowed = set(sys.stdlib_module_names) | {"lg_registry"}
        forbidden_stdlib = {"urllib", "http", "socket", "ftplib", "smtplib", "ssl"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported - allowed, set())
        self.assertEqual(imported & forbidden_stdlib, set())

    def test_execution_digest_matches_runner_and_real_checkpoint(self) -> None:
        import d066_synthetic as syn
        import lg_experiment as lge

        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)
        # 1. Every T1 FitKey (including G20 repeat=1, head_only, cuts, inner splits) matches runner key_digest.
        t1_exec, _ = lgf._t1_base_and_later_reads()
        self.assertEqual(len(t1_exec), 340)
        for fk in t1_exec:
            u = lge.work_unit_for_fit_key(fk, 11)
            self.assertEqual(
                lgf.execution_digest(11, fk, mc_id),
                lge.key_digest(u, mc_id),
                msg=f"T1 digest mismatch for {fk}",
            )
        # 2. Sampled PkgH, PkgJ, T2a, T2b, T3, T4a keys (incl. draw>0, inner, gonly, head) match runner.
        sampled: list[lgr.FitKey] = []
        for tier in ("PkgH", "PkgJ", "T2a", "T2b", "T3", "T4a"):
            for idx, entry in lgr.iter_tier(tier):
                if idx >= 3:
                    break
                exp = lgr.expand_cell_keys(entry, include_controls=(entry.kind != "gonly"))
                sampled.extend(list(exp.all_keys())[:4])
        self.assertGreater(len(sampled), 20)
        for fk in sampled:
            u = lge.work_unit_for_fit_key(fk, 11)
            self.assertEqual(
                lgf.execution_digest(11, fk, mc_id),
                lge.key_digest(u, mc_id),
                msg=f"A3/A4 digest mismatch for {fk}",
            )

        # 3. End-to-end integration against a real runner-produced checkpoint on disk.
        tiny_cfg = syn.FitConfig(epochs=1)
        tiny_cfg_dict = {
            "epochs": tiny_cfg.epochs,
            "lr": tiny_cfg.lr,
            "weight_decay": tiny_cfg.weight_decay,
            "dropout": tiny_cfg.dropout,
            "hidden": tiny_cfg.hidden,
        }
        fk_real = next(
            fk for fk in sampled
            if fk.generator == "known1hop" and fk.kind == "full" and fk.sample_size == 109
        )
        unit = lge._bind_unit(lge.work_unit_for_fit_key(fk_real, 5), tiny_cfg, 12)
        expected_digest = lge.key_digest(unit, mc_id)
        self.assertEqual(
            lgf.execution_digest(5, fk_real, mc_id, n_test=12, fit_config=tiny_cfg_dict),
            expected_digest,
        )
        placement = lgf.FleetPlacement(
            panels={g: lgf.PanelPlacement(g, mc_id, 1) for g in lgr.A3_GENERATORS},
            t1_class=mc_id,
        )
        table = lgf.build_assignment_table_from_keys(
            placement,
            panel_keys={"known1hop": [("T2a", 5, fk_real)]},
            run_id="real-run",
            assignment_revision=1,
            n_test=12,
            fit_config=tiny_cfg_dict,
        )
        lgf.assert_box_owns_key(table, "known1hop:0", expected_digest)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src_work = base / "box_work"
            recv_work = base / "recv_work"
            arch_dir = base / "archives"
            summary = lge.run_work_units(
                (unit,), src_work, cfg=tiny_cfg, n_test=12, machine_class=mc, readings_hook=None
            )
            self.assertEqual(summary.executed, 1)
            sealed = lgf.pack_slice_archive(
                "known1hop:0",
                src_work / "checkpoints",
                arch_dir,
                table,
                tier="T2a",
                seed=5,
                parity_receipt_digest="a" * 64,
            )
            acc = lgf.CoordinatorAcceptanceLedger().accept_slice(
                sealed.archive_path,
                sealed.manifest_path,
                table,
                box_id="known1hop:0",
                tier="T2a",
                seed=5,
                host_key_fingerprint="ssh-ed25519:k0",
            )
            got = lgf.verify_and_import_slice(
                sealed.archive_path,
                sealed.manifest_path,
                recv_work / "checkpoints",
                table,
                expected_class=mc_id,
                acceptance_ledger=acc,
            )
            self.assertEqual(got, (expected_digest,))
            chk = lge.inspect_checkpoints((unit,), recv_work, cfg=tiny_cfg, n_test=12, machine_class=mc)
            self.assertEqual(chk.terminal_ok, 1)
            self.assertEqual(chk.corrupt_keys, ())
            self.assertEqual(chk.missing_keys, ())

    def test_assignment_unique(self) -> None:
        placement = lgf.FleetPlacement(
            panels={
                "known1hop": lgf.PanelPlacement("known1hop", "cls_a", 2),
                "twohop": lgf.PanelPlacement("twohop", "cls_a", 2),
                "falseedge": lgf.PanelPlacement("falseedge", "cls_b", 1),
                "screened": lgf.PanelPlacement("screened", "cls_b", 2),
                "nonlin": lgf.PanelPlacement("nonlin", "cls_b", 2),
            },
            t1_class="cls_a",
        )
        panel_keys = {
            gen: [(11, _make_key(gen, "strong", f"cfg{i}")) for i in range(6)]
            for gen in lgr.A3_GENERATORS
        }
        t1_keys = [(11, _make_key("known1hop", "noise", "t1_a")), (11, _make_key("twohop", "noise", "t1_b"))]
        table = lgf.build_assignment_table_from_keys(placement, panel_keys, t1_keys=t1_keys)

        digests = [e.key_digest for e in table.entries]
        self.assertEqual(len(digests), len(set(digests)))
        self.assertEqual(len(table.digest_to_box), len(digests))

        first = table.entries[0]
        lgf.assert_box_owns_key(table, first.box_id, first.key_digest)
        with self.assertRaises(lgf.FleetError):
            lgf.assert_box_owns_key(table, "nonexistent:99", first.key_digest)

        # Assigning one key digest to two different boxes is refused at manifest build.
        dup_entry = lgf.AssignmentEntry(
            key_digest=first.key_digest,
            generator=first.generator,
            machine_class=first.machine_class,
            box_index=first.box_index + 1,
            box_id=f"{first.generator}:{first.box_index + 1}",
            tier=first.tier,
            seed=first.seed,
            fit_key=first.fit_key,
            is_t1_copy=first.is_t1_copy,
        )
        with self.assertRaises(lgf.FleetError):
            lgf.validate_assignment_entries((*table.entries, dup_entry))

    def test_digest_round_robin_no_cross_gen_t1_whole_and_off_class_copies(self) -> None:
        placement = lgf.FleetPlacement(
            panels={
                "known1hop": lgf.PanelPlacement("known1hop", "cls_k", 3),
                "twohop": lgf.PanelPlacement("twohop", "cls_t", 2),
                "falseedge": lgf.PanelPlacement("falseedge", "cls_f", 2),
                "screened": lgf.PanelPlacement("screened", "cls_s", 4),
                "nonlin": lgf.PanelPlacement("nonlin", "cls_n", 4),
            },
            t1_class="cls_t",
        )
        panel_keys = {
            gen: [(11, _make_key(gen, "moderate", f"m{i}")) for i in range(9)]
            for gen in lgr.A3_GENERATORS
        }
        t1_keys = [
            (11, _make_key("known1hop", "strong", "t1_k")),
            (11, _make_key("twohop", "strong", "t1_t")),
            (11, _make_key("twohop", "strong", "t1_t", repeat=1)),
            (11, _make_key("falseedge", "strong", "t1_f")),
            (11, _make_key("screened", "strong", "t1_s")),
        ]
        off_class_reads = {
            "known1hop": [(11, _make_key("known1hop", "strong", "t1_k"))],
            "twohop": [(11, _make_key("twohop", "strong", "t1_t"))],
            "falseedge": [(11, _make_key("falseedge", "strong", "t1_f"))],
            "screened": [(11, _make_key("screened", "strong", "t1_s"))],
            "nonlin": [],
        }

        table_a = lgf.build_assignment_table_from_keys(
            placement, panel_keys, t1_keys=t1_keys, t1_reads_by_gen=off_class_reads
        )
        table_b = lgf.build_assignment_table_from_keys(
            placement, panel_keys, t1_keys=list(reversed(t1_keys)), t1_reads_by_gen=off_class_reads
        )
        self.assertEqual(table_a.table_sha256, table_b.table_sha256)
        self.assertEqual(len(table_a.table_sha256), 64)

        # T1 runs whole on box 0 of twohop (the only panel on t1_class).
        t1_entries = [e for e in table_a.entries if e.tier == "T1" and not e.is_t1_copy]
        self.assertEqual(len(t1_entries), 5)
        self.assertEqual({e.box_id for e in t1_entries}, {"twohop:0"})
        self.assertEqual({e.machine_class for e in t1_entries}, {"cls_t"})

        # Off-class panels get their T1 copies on their own class; t1_class panel (twohop) gets none.
        copy_entries = [e for e in table_a.entries if e.is_t1_copy]
        self.assertEqual({e.generator for e in copy_entries}, {"known1hop", "falseedge", "screened"})
        for entry in copy_entries:
            self.assertEqual(entry.machine_class, placement.panels[entry.generator].machine_class)
            self.assertNotEqual(entry.machine_class, placement.t1_class)

        # Within each panel, non-T1-whole keys are digest-sorted and assigned by i mod n_g.
        for gen in lgr.A3_GENERATORS:
            n_g = placement.panels[gen].box_count
            p_entries = [
                e for e in table_a.entries if (e.tier != "T1" or e.is_t1_copy) and e.generator == gen
            ]
            digests = [e.key_digest for e in p_entries]
            self.assertEqual(digests, sorted(digests))
            for idx, entry in enumerate(p_entries):
                self.assertEqual(entry.box_index, idx % n_g)
                self.assertEqual(entry.box_id, f"{gen}:{idx % n_g}")
                self.assertEqual(entry.fit_key.generator, gen)

        # Cross-generator key inside a panel is refused.
        bad_panel_keys = dict(panel_keys)
        bad_panel_keys["screened"] = [(11, _make_key("twohop", "strong", "leaked"))]
        with self.assertRaises(lgf.FleetError):
            lgf.build_assignment_table_from_keys(placement, bad_panel_keys, t1_keys=t1_keys)

    def test_t1_registry_assignment_places_all_3400_executions_on_one_box(self) -> None:
        placement = lgf.FleetPlacement(
            panels={
                "known1hop": lgf.PanelPlacement("known1hop", "cls_a", 2),
                "twohop": lgf.PanelPlacement("twohop", "cls_b", 2),
                "falseedge": lgf.PanelPlacement("falseedge", "cls_a", 2),
                "screened": lgf.PanelPlacement("screened", "cls_b", 2),
                "nonlin": lgf.PanelPlacement("nonlin", "cls_b", 2),
            },
            t1_class="cls_a",
        )
        t1_table = lgf.build_t1_assignment_table(placement)
        t1_whole = [e for e in t1_table.entries if not e.is_t1_copy]
        self.assertEqual(len(t1_whole), 3400)
        self.assertEqual({e.box_id for e in t1_whole}, {"known1hop:0"})
        # Off-class T1 copies for cls_b panels: twohop=1030, screened=360, nonlin=0.
        copies_by_gen: dict[str, int] = {}
        for entry in t1_table.entries:
            if entry.is_t1_copy:
                copies_by_gen[entry.generator] = copies_by_gen.get(entry.generator, 0) + 1
        self.assertEqual(copies_by_gen, {"twohop": 1030, "screened": 360})


def _write_fake_checkpoint(root: Path, digest: str, payload: str) -> Path:
    cdir = root / digest[:2] / digest
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "result.json").write_text(
        json.dumps({"key_digest": digest, "payload": payload}, sort_keys=True),
        encoding="utf-8",
    )
    return cdir


class SealedArchiveAndDeadBoxTests(unittest.TestCase):
    """Piece 2: content-addressed sealed archives, cross-box wait, and dead-box revocation."""

    def _two_box_table(self) -> tuple[lgf.FleetPlacement, lgf.AssignmentTable]:
        placement = lgf.FleetPlacement(
            panels={
                "known1hop": lgf.PanelPlacement("known1hop", "cls_a", 1),
                "twohop": lgf.PanelPlacement("twohop", "cls_a", 2),
                "falseedge": lgf.PanelPlacement("falseedge", "cls_a", 1),
                "screened": lgf.PanelPlacement("screened", "cls_b", 1),
                "nonlin": lgf.PanelPlacement("nonlin", "cls_b", 1),
            },
            t1_class="cls_a",
        )
        panel_keys = {
            gen: [(11, _make_key(gen, "strong", f"k{i}")) for i in range(4)]
            for gen in lgr.A3_GENERATORS
        }
        table = lgf.build_assignment_table_from_keys(placement, panel_keys)
        return placement, table

    def test_archive_refuses_wrong_class_wrong_owner_duplicate_key_and_tampering(self) -> None:
        _, table = self._two_box_table()
        box0_keys = table.box_to_digests["twohop:0"]
        box1_keys = table.box_to_digests["twohop:1"]
        self.assertEqual(len(box0_keys), 2)
        self.assertEqual(len(box1_keys), 2)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            b0_dir = base / "box0"
            b1_dir = base / "box1"
            arch_dir = base / "archives"
            recv_dir = base / "receiver"
            for d in box0_keys:
                _write_fake_checkpoint(b0_dir, d, "b0_val")
            for d in box1_keys:
                _write_fake_checkpoint(b1_dir, d, "b1_val")

            sealed0 = lgf.pack_box_archive(
                "twohop:0", b0_dir, arch_dir, table, parity_receipt_digest="p" * 64
            )
            self.assertTrue(sealed0.archive_path.name.startswith(sealed0.archive_sha256))

            # Importing without coordinator acceptance is refused.
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    sealed0.archive_path,
                    sealed0.manifest_path,
                    recv_dir,
                    table,
                    expected_class="cls_a",
                    acceptance_ledger=lgf.CoordinatorAcceptanceLedger(),
                )

            acc = lgf.CoordinatorAcceptanceLedger().accept_slice(
                sealed0.archive_path,
                sealed0.manifest_path,
                table,
                box_id="twohop:0",
                host_key_fingerprint="ssh-ed25519:twohop0",
                expected_host_key="ssh-ed25519:twohop0",
            )

            # Wrong machine class refused.
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    sealed0.archive_path,
                    sealed0.manifest_path,
                    recv_dir,
                    table,
                    expected_class="cls_b",
                    acceptance_ledger=acc,
                )

            # Wrong owner claimed in manifest refused.
            bad_owner_manifest = base / "bad_owner.json"
            m_data = json.loads(sealed0.manifest_path.read_text(encoding="utf-8"))
            m_data["box_id"] = "twohop:1"
            bad_owner_manifest.write_text(json.dumps(m_data), encoding="utf-8")
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    sealed0.archive_path,
                    bad_owner_manifest,
                    recv_dir,
                    table,
                    expected_class="cls_a",
                    acceptance_ledger=acc,
                )

            # Valid import succeeds, and importing a duplicate archive holding the same keys fails.
            imported: set[str] = set()
            got = lgf.verify_and_import_archive(
                sealed0.archive_path,
                sealed0.manifest_path,
                recv_dir,
                table,
                expected_class="cls_a",
                acceptance_ledger=acc,
                imported_keys=imported,
            )
            self.assertEqual(set(got), set(box0_keys))
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    sealed0.archive_path,
                    sealed0.manifest_path,
                    recv_dir,
                    table,
                    expected_class="cls_a",
                    acceptance_ledger=acc,
                    imported_keys=imported,
                )

            # 1-byte archive tampering fails verification against coordinator acceptance.
            tampered_arch = base / "tampered.tar.gz"
            raw = bytearray(sealed0.archive_path.read_bytes())
            raw[-1] ^= 0xFF
            tampered_arch.write_bytes(bytes(raw))
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    tampered_arch,
                    sealed0.manifest_path,
                    base / "recv2",
                    table,
                    expected_class="cls_a",
                    acceptance_ledger=acc,
                )

    def test_cross_box_read_waits(self) -> None:
        _, table = self._two_box_table()
        box0_keys = table.box_to_digests["twohop:0"]
        box1_keys = table.box_to_digests["twohop:1"]
        all_twohop = (*box0_keys, *box1_keys)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            b0_dir = base / "host0"
            b1_dir = base / "host1"
            arch_dir = base / "archives"
            for d in box0_keys:
                _write_fake_checkpoint(b0_dir, d, "host0_val")
            # Host 1 writes live uncommitted files; host 0 must still report pending, never read live dir.
            for d in box1_keys:
                _write_fake_checkpoint(b1_dir, d, "host1_live")

            pending = lgf.resolve_cross_box_read(
                all_twohop, "twohop:0", b0_dir, table, imported_boxes=()
            )
            self.assertEqual(pending.status, "pending")
            self.assertEqual(pending.waiting_on_boxes, ("twohop:1",))
            self.assertEqual(pending.checkpoint_dirs, {})

            sealed1 = lgf.pack_box_archive(
                "twohop:1", b1_dir, arch_dir, table, parity_receipt_digest="q" * 64
            )
            acc = lgf.CoordinatorAcceptanceLedger().accept_slice(
                sealed1.archive_path,
                sealed1.manifest_path,
                table,
                box_id="twohop:1",
                host_key_fingerprint="ssh-ed25519:twohop1",
            )
            lgf.verify_and_import_archive(
                sealed1.archive_path,
                sealed1.manifest_path,
                b0_dir,
                table,
                expected_class="cls_a",
                acceptance_ledger=acc,
            )
            ready = lgf.resolve_cross_box_read(
                all_twohop, "twohop:0", b0_dir, table, imported_boxes=("twohop:1",)
            )
            self.assertEqual(ready.status, "ready")
            self.assertEqual(ready.waiting_on_boxes, ())
            self.assertEqual(set(ready.checkpoint_dirs), set(all_twohop))

    def test_dead_box(self) -> None:
        _, table = self._two_box_table()
        box0_keys = table.box_to_digests["twohop:0"]
        box1_keys = table.box_to_digests["twohop:1"]
        all_twohop = (*box0_keys, *box1_keys)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            host0 = base / "host0"
            host1_dead = base / "host1_dead"
            host1_repl = base / "host1_repl"
            arch_dir = base / "archives"

            for d in box0_keys:
                _write_fake_checkpoint(host0, d, "from_box0")
            # Dead box 1 dies mid-partition (writes only first key, then later finishes a stale archive).
            _write_fake_checkpoint(host1_dead, box1_keys[0], "stale_dead")

            ledger = lgf.RevocationLedger()
            # Cross-class replacement is refused.
            with self.assertRaises(lgf.FleetError):
                ledger.revoke(
                    table,
                    revoked_box_id="twohop:1",
                    replacement_box_id="twohop:1-repl",
                    machine_class="cls_b",
                    replacement_parity_digest="r" * 64,
                    reason="host1 died mid-partition",
                )

            ledger = ledger.revoke(
                table,
                revoked_box_id="twohop:1",
                replacement_box_id="twohop:1-repl",
                machine_class="cls_a",
                replacement_parity_digest="r" * 64,
                reason="host1 died mid-partition",
            )
            # Before replacement seals, reading waits on the replacement box.
            pending = lgf.resolve_cross_box_read(
                all_twohop, "twohop:0", host0, table, imported_boxes=(), ledger=ledger
            )
            self.assertEqual(pending.status, "pending")
            self.assertEqual(pending.waiting_on_boxes, ("twohop:1-repl",))

            # Replacement fits every key of the revoked partition and seals with its own parity receipt.
            for d in box1_keys:
                _write_fake_checkpoint(host1_repl, d, "from_replacement")
            sealed_repl = lgf.pack_box_archive(
                "twohop:1-repl",
                host1_repl,
                arch_dir,
                table,
                parity_receipt_digest="r" * 64,
                ledger=ledger,
            )
            acc = lgf.CoordinatorAcceptanceLedger().accept_slice(
                sealed_repl.archive_path,
                sealed_repl.manifest_path,
                table,
                box_id="twohop:1-repl",
                host_key_fingerprint="ssh-ed25519:repl",
                ledger=ledger,
            )
            imported: set[str] = set(box0_keys)
            lgf.verify_and_import_archive(
                sealed_repl.archive_path,
                sealed_repl.manifest_path,
                host0,
                table,
                expected_class="cls_a",
                acceptance_ledger=acc,
                ledger=ledger,
                imported_keys=imported,
            )

            ready = lgf.resolve_cross_box_read(
                all_twohop,
                "twohop:0",
                host0,
                table,
                imported_boxes=("twohop:1-repl",),
                ledger=ledger,
            )
            self.assertEqual(ready.status, "ready")
            for d in box1_keys:
                rec = json.loads((ready.checkpoint_dirs[d] / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(rec["payload"], "from_replacement")

            # Dead box 1 comes back late, finishes its remaining key, and tries to pack/submit: refused.
            _write_fake_checkpoint(host1_dead, box1_keys[1], "stale_dead")
            late_archive = lgf.pack_box_archive(
                "twohop:1", host1_dead, base / "late_arch", table, parity_receipt_digest="d" * 64
            )
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    late_archive.archive_path,
                    late_archive.manifest_path,
                    host0,
                    table,
                    expected_class="cls_a",
                    acceptance_ledger=acc,
                    ledger=ledger,
                )

    def _multi_seed_two_box_table(self) -> lgf.AssignmentTable:
        placement = lgf.FleetPlacement(
            panels={
                "known1hop": lgf.PanelPlacement("known1hop", "cls_a", 1),
                "twohop": lgf.PanelPlacement("twohop", "cls_a", 2),
                "falseedge": lgf.PanelPlacement("falseedge", "cls_a", 1),
                "screened": lgf.PanelPlacement("screened", "cls_b", 1),
                "nonlin": lgf.PanelPlacement("nonlin", "cls_b", 1),
            },
            t1_class="cls_a",
        )
        twohop_keys = [
            ("T2a", seed, _make_key("twohop", "strong", f"cfg{i}"))
            for seed in (11, 12, 13)
            for i in range(6)
        ]
        return lgf.build_assignment_table_from_keys(
            placement,
            panel_keys={"twohop": twohop_keys},
            run_id="fleet-run-1",
            assignment_revision=2,
        )

    def test_seal_before_pull_two_host_interruption_and_forged_receipt(self) -> None:
        table = self._multi_seed_two_box_table()
        b0_s11 = table.slice_digests("twohop:0", "T2a", 11)
        b1_s11 = table.slice_digests("twohop:1", "T2a", 11)
        b0_s12 = table.slice_digests("twohop:0", "T2a", 12)
        b1_s12 = table.slice_digests("twohop:1", "T2a", 12)
        b0_s13 = table.slice_digests("twohop:0", "T2a", 13)
        self.assertTrue(all((b0_s11, b1_s11, b0_s12, b1_s12, b0_s13)))

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            h0 = base / "h0"
            h1 = base / "h1"
            h1_repl = base / "h1_repl"
            arch_dir = base / "arch"
            pub_dir = base / "pub"

            for d in (*b0_s11, *b0_s12, *b0_s13):
                _write_fake_checkpoint(h0, d, "box0")
            for d in (*b1_s11, *b1_s12):
                _write_fake_checkpoint(h1, d, "box1")

            # Both hosts finish seed 11; coordinator pulls & accepts both slices.
            a0_11 = lgf.pack_slice_archive("twohop:0", h0, arch_dir, table, tier="T2a", seed=11, parity_receipt_digest="p0" * 32)
            a1_11 = lgf.pack_slice_archive("twohop:1", h1, arch_dir, table, tier="T2a", seed=11, parity_receipt_digest="p1" * 32)
            acc = lgf.CoordinatorAcceptanceLedger()
            acc = acc.accept_slice(a0_11.archive_path, a0_11.manifest_path, table, box_id="twohop:0", tier="T2a", seed=11, host_key_fingerprint="fp0")
            acc = acc.accept_slice(a1_11.archive_path, a1_11.manifest_path, table, box_id="twohop:1", tier="T2a", seed=11, host_key_fingerprint="fp1")

            # Host 1 seals seed 12 locally, then dies BEFORE coordinator pulls seed 12 (test_seal_before_pull).
            a1_12_local = lgf.pack_slice_archive("twohop:1", h1, arch_dir, table, tier="T2a", seed=12, parity_receipt_digest="p1" * 32)
            a0_12 = lgf.pack_slice_archive("twohop:0", h0, arch_dir, table, tier="T2a", seed=12, parity_receipt_digest="p0" * 32)
            acc = acc.accept_slice(a0_12.archive_path, a0_12.manifest_path, table, box_id="twohop:0", tier="T2a", seed=12, host_key_fingerprint="fp0")

            # Revoke host 1 with acceptance_ledger: seed 11 stands on host 1; ONLY unaccepted seeds (12, 13) move!
            ledger = lgf.RevocationLedger().revoke(
                table,
                revoked_box_id="twohop:1",
                replacement_box_id="twohop:1-repl",
                machine_class="cls_a",
                replacement_parity_digest="pr" * 32,
                reason="died after local seal of seed 12 before coordinator pull",
                acceptance_ledger=acc,
            )
            self.assertEqual(ledger.effective_owner_for_slice("twohop:1", "T2a", 11), "twohop:1")
            self.assertEqual(ledger.effective_owner_for_slice("twohop:1", "T2a", 12), "twohop:1-repl")
            self.assertEqual(ledger.expected_keys_for_slice(table, "twohop:1-repl", "T2a", 11), ())
            self.assertEqual(set(ledger.expected_keys_for_slice(table, "twohop:1-repl", "T2a", 12)), set(b1_s12))

            # Recovered local archive from dead box 1 for unaccepted seed 12 is REFUSED at pull and import.
            with self.assertRaises(lgf.FleetError):
                acc.accept_slice(
                    a1_12_local.archive_path, a1_12_local.manifest_path, table,
                    box_id="twohop:1", tier="T2a", seed=12, host_key_fingerprint="fp1", ledger=ledger,
                )
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_slice(
                    a1_12_local.archive_path, a1_12_local.manifest_path, pub_dir, table,
                    expected_class="cls_a", acceptance_ledger=acc, ledger=ledger,
                )

            # Replacement fits & seals seed 12; coordinator pulls & accepts it.
            for d in b1_s12:
                _write_fake_checkpoint(h1_repl, d, "box1_repl")
            ar_12 = lgf.pack_slice_archive(
                "twohop:1-repl", h1_repl, arch_dir, table,
                tier="T2a", seed=12, parity_receipt_digest="pr" * 32, ledger=ledger,
            )
            acc = acc.accept_slice(
                ar_12.archive_path, ar_12.manifest_path, table,
                box_id="twohop:1-repl", tier="T2a", seed=12, host_key_fingerprint="fpr", ledger=ledger,
            )

            # test_archive_forged_receipt: forged archive with copied parity receipt & rehashed manifest refused.
            forged_dir = base / "forged_src"
            for d in b1_s11:
                _write_fake_checkpoint(forged_dir, d, "FORGED_PREDICTION")
            forged_arch = lgf.pack_slice_archive(
                "twohop:1", forged_dir, base / "forged_inbox", table,
                tier="T2a", seed=11, parity_receipt_digest="p1" * 32,
            )
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_slice(
                    forged_arch.archive_path, forged_arch.manifest_path, pub_dir, table,
                    expected_class="cls_a", acceptance_ledger=acc, ledger=ledger,
                )

            imported: set[str] = set()
            for arch in (a0_11, a1_11, a0_12, ar_12):
                lgf.verify_and_import_slice(
                    arch.archive_path, arch.manifest_path, pub_dir, table,
                    expected_class="cls_a", acceptance_ledger=acc, ledger=ledger, imported_keys=imported,
                )
            self.assertEqual(imported, {*b0_s11, *b1_s11, *b0_s12, *b1_s12})

            # test_two_host_interruption: host 0 finishes seed 13, replacement never finishes seed 13 -> INCOMPLETE 2/10.
            a0_13 = lgf.pack_slice_archive("twohop:0", h0, arch_dir, table, tier="T2a", seed=13, parity_receipt_digest="p0" * 32)
            acc = acc.accept_slice(a0_13.archive_path, a0_13.manifest_path, table, box_id="twohop:0", tier="T2a", seed=13, host_key_fingerprint="fp0")
            complete, incomplete, status = lgf.publishable_seeds_for_tier(
                table, "T2a", acc, ledger=ledger, seeds=lgf.CONFIRM_SEEDS
            )
            self.assertEqual(complete, (11, 12))
            self.assertEqual(incomplete, tuple(range(13, 21)))
            self.assertEqual(status, "INCOMPLETE 2/10")

    def test_a4_import(self) -> None:
        placement = lgf.FleetPlacement(
            panels={g: lgf.PanelPlacement(g, "A", 1) for g in lgr.A3_GENERATORS},
            t1_class="A",
        )
        fk_imp = _make_key("screened", "strong", "imp_key")
        fk_fit = _make_key("screened", "strong", "fit_key")
        d_imp = lgf.execution_digest(11, fk_imp, "A")
        d_fit = lgf.execution_digest(11, fk_fit, "A")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            a4_root = base / "a4_checkpoints"
            local_root = base / "local_checkpoints"
            pkgh_m = base / "pkgh" / "manifest.json"
            pkgj_m = base / "pkgj" / "manifest.json"
            pkgh_m.parent.mkdir(parents=True, exist_ok=True)
            pkgj_m.parent.mkdir(parents=True, exist_ok=True)
            pkgh_m.write_text('{"tier":"PkgH"}\n', encoding="utf-8")
            pkgj_m.write_text('{"tier":"PkgJ"}\n', encoding="utf-8")

            cdir_imp = _write_fake_checkpoint(a4_root, d_imp, "sealed_a4_result")
            imp_entry = lgf.A4ImportEntry(
                generator="screened",
                tier="T2a",
                machine_class="A",
                seed=11,
                fit_key=fk_imp,
                key_digest=d_imp,
                source_bundle="PkgH",
                checkpoint_sha256=lgf.hash_checkpoint_dir(cdir_imp),
            )
            imp_path = base / "a4_imports.json"
            sealed_imp = lgf.seal_a4_imports(
                imp_path,
                machine_class="A",
                pkgh_manifest_path=pkgh_m,
                pkgj_manifest_path=pkgj_m,
                entries=(imp_entry,),
            )
            loaded_imp = lgf.load_and_verify_a4_imports(
                imp_path,
                pkgh_manifest_path=pkgh_m,
                pkgj_manifest_path=pkgj_m,
                expected_sha256=sealed_imp.imports_sha256,
            )
            self.assertEqual(loaded_imp.digests, frozenset({d_imp}))
            self.assertEqual(loaded_imp.counts_by_gen_tier, {"screened": {"T2a": 1}})

            # Assignment skips imported keys (0 refits) and assigns only non-imported keys.
            table = lgf.build_assignment_table_from_keys(
                placement,
                panel_keys={"screened": [("T2a", 11, fk_imp), ("T2a", 11, fk_fit)]},
                a4_imports=loaded_imp,
            )
            self.assertNotIn(d_imp, table.digest_to_box)
            self.assertEqual(table.digest_to_box[d_fit], "screened:0")
            self.assertEqual(table.a4_imports_sha256, sealed_imp.imports_sha256)

            # Reading resolves the imported key directly from A4 bundle with zero refits.
            _write_fake_checkpoint(local_root, d_fit, "fitted_on_fleet")
            ready = lgf.resolve_cross_box_read(
                (d_imp, d_fit),
                "screened:0",
                local_root,
                table,
                a4_imports=loaded_imp,
                a4_checkpoint_root=a4_root,
            )
            self.assertEqual(ready.status, "ready")
            self.assertEqual(ready.checkpoint_dirs[d_imp], cdir_imp)

            # Box archive trying to add an imported key is refused.
            unfiltered_table = lgf.build_assignment_table_from_keys(
                placement,
                panel_keys={"screened": [("T2a", 11, fk_imp), ("T2a", 11, fk_fit)]},
            )
            _write_fake_checkpoint(local_root, d_imp, "illegal_refit")
            with self.assertRaises(lgf.FleetError):
                lgf.pack_slice_archive(
                    "screened:0",
                    local_root,
                    base / "bad_arch",
                    unfiltered_table,
                    tier="T2a",
                    seed=11,
                    parity_receipt_digest="a" * 64,
                    a4_imports=loaded_imp,
                )

            # Altering 1 byte of the A4 checkpoint fails audit (never refits).
            (cdir_imp / "result.json").write_text('{"tampered":true}', encoding="utf-8")
            with self.assertRaises(lgf.FleetError):
                lgf.resolve_cross_box_read(
                    (d_imp, d_fit),
                    "screened:0",
                    local_root,
                    table,
                    a4_imports=loaded_imp,
                    a4_checkpoint_root=a4_root,
                )

            # Removing the A4 checkpoint also fails audit.
            for p in list(cdir_imp.iterdir()):
                p.unlink()
            cdir_imp.rmdir()
            with self.assertRaises(lgf.FleetError):
                lgf.resolve_a4_imported_checkpoint(loaded_imp, d_imp, a4_root)


class PricingAndStopConditionTests(unittest.TestCase):
    """Piece 3: per-box schedule pricing, section 9 worked numbers, and stop conditions."""

    def _one_class_placement(self, counts: tuple[int, int, int, int, int]) -> lgf.FleetPlacement:
        return lgf.FleetPlacement(
            panels={
                gen: lgf.PanelPlacement(gen, "A", n)
                for gen, n in zip(lgr.A3_GENERATORS, counts, strict=True)
            },
            t1_class="A",
        )

    def test_schedule_pricing(self) -> None:
        # A3 rev 14 one-class worked numbers (seed-slice seals on reserved core, pull/accept, tier barriers).
        q15 = lgf.price_schedule(self._one_class_placement((2, 3, 2, 4, 4)), {"A": 8.0})
        self.assertEqual(round(q15.cost_exact, 2), 491.96)
        self.assertEqual(q15.wall_h, 4.66)
        self.assertEqual(q15.boxes, 15)
        self.assertTrue(q15.under_500)
        lgf.check_stop_conditions(q15)

        q10 = lgf.price_schedule(self._one_class_placement((2, 2, 2, 2, 2)), {"A": 8.0})
        self.assertEqual(round(q10.cost_exact, 2), 440.52)
        self.assertEqual(q10.wall_h, 6.55)
        self.assertTrue(q10.under_500)
        lgf.check_stop_conditions(q10)

        # Delayed-pull fixture (0.03 h): 15 boxes at $8/h projects $501.88 and stops.
        q15_slow_pull = lgf.price_schedule(
            self._one_class_placement((2, 3, 2, 4, 4)),
            {"A": 8.0},
            timing=lgf.ScheduleTiming(t_pull_accept=0.03),
        )
        self.assertEqual(round(q15_slow_pull.cost_exact, 2), 501.88)
        self.assertFalse(q15_slow_pull.under_500)
        with self.assertRaises(lgf.StopConditionError):
            lgf.check_stop_conditions(q15_slow_pull)

        # 15 boxes with every box waiting for T1 projects $510.97 and stops.
        q15_t1_bar = lgf.price_schedule(
            self._one_class_placement((2, 3, 2, 4, 4)),
            {"A": 8.0},
            timing=lgf.ScheduleTiming(t1_barrier=True),
        )
        self.assertEqual(round(q15_t1_bar.cost_exact, 2), 510.97)
        with self.assertRaises(lgf.StopConditionError):
            lgf.check_stop_conditions(q15_t1_bar)

        # 17 boxes at $8/h projects $514.34 (3.92 h) and STOPS; without intermediate seals/pulls/decisions
        # it prices under $500 ($488.22), proving intermediate seals, acceptances & decisions trigger the stop.
        p17 = self._one_class_placement((3, 3, 3, 4, 4))
        q17 = lgf.price_schedule(p17, {"A": 8.0})
        self.assertEqual(round(q17.cost_exact, 2), 514.34)
        self.assertEqual(q17.wall_h, 3.92)
        self.assertEqual(q17.wall_h_precise, 3.918)
        self.assertFalse(q17.under_500)
        with self.assertRaises(lgf.StopConditionError):
            lgf.check_stop_conditions(q17)

        q17_no_interm = lgf.price_schedule(
            p17,
            {"A": 8.0},
            timing=lgf.ScheduleTiming(t_slice=0.0, t_pull_accept=0.0, t_decide=0.0),
        )
        self.assertLess(q17_no_interm.cost_exact, 500.0)
        self.assertEqual(round(q17_no_interm.cost_exact, 2), 485.21)

        q15_fg_seal = lgf.price_schedule(
            self._one_class_placement((2, 3, 2, 4, 4)),
            {"A": 8.0},
            timing=lgf.ScheduleTiming(foreground_seal=True, t_slice=0.05),
        )
        self.assertEqual(round(q15_fg_seal.cost_exact, 2), 715.75)

        # With A4 frozen reuse (11,500 keys on class "A"), 17 boxes prices at $512.84 in 3.902 h (still stop).
        q17_reuse = lgf.price_schedule(
            p17,
            {"A": 8.0},
            reuse_by_gen_tier=lgf.DEFAULT_A4_REUSE_COUNTS,
            reuse_class="A",
        )
        self.assertEqual(round(q17_reuse.cost_exact, 2), 512.84)
        self.assertEqual(q17_reuse.wall_h_precise, 3.902)
        with self.assertRaises(lgf.StopConditionError):
            lgf.check_stop_conditions(q17_reuse)

        # 25 boxes at $3/h projects 3.09 h / $224.82 and proceeds.
        q25 = lgf.price_schedule(self._one_class_placement((4, 5, 4, 6, 6)), {"A": 3.0})
        self.assertEqual(round(q25.cost_exact, 2), 224.82)
        self.assertEqual(q25.wall_h, 3.09)
        lgf.check_stop_conditions(q25)

        # Unrounded $500.004 stops even though round(500.004) == 500.
        rate_500004 = 8.0 * (500.004 / q15.cost_exact)
        q_edge = lgf.price_schedule(self._one_class_placement((2, 3, 2, 4, 4)), {"A": rate_500004})
        self.assertEqual(q_edge.cost, 500)
        self.assertAlmostEqual(q_edge.cost_exact, 500.004, places=3)
        self.assertFalse(q_edge.under_500)
        with self.assertRaises(lgf.StopConditionError):
            lgf.check_stop_conditions(q_edge)

        # A3 rev 14 five-class mixed-rate worked numbers (T1 on twohop's class).
        mixed_rates = {"c_k1h": 3.0, "c_two": 5.0, "c_false": 3.0, "c_scr": 8.0, "c_nl": 6.0}
        cls_map = dict(zip(lgr.A3_GENERATORS, mixed_rates, strict=True))
        p12 = lgf.FleetPlacement(
            panels={
                g: lgf.PanelPlacement(g, cls_map[g], n)
                for g, n in zip(lgr.A3_GENERATORS, (2, 2, 2, 3, 3), strict=True)
            },
            t1_class="c_two",
        )
        q12_mix = lgf.price_schedule(p12, mixed_rates)
        self.assertEqual(round(q12_mix.cost_exact, 2), 309.63)
        self.assertEqual(q12_mix.wall_h_precise, 5.385)

        p17_mix = lgf.FleetPlacement(
            panels={
                g: lgf.PanelPlacement(g, cls_map[g], n)
                for g, n in zip(lgr.A3_GENERATORS, (3, 3, 3, 4, 4), strict=True)
            },
            t1_class="c_two",
        )
        q17_mix = lgf.price_schedule(p17_mix, mixed_rates)
        self.assertEqual(round(q17_mix.cost_exact, 2), 342.75)
        self.assertEqual(q17_mix.wall_h, 4.08)
        self.assertEqual(q17_mix.wall_h_precise, 4.079)

        # Near-$495 mixed-rate fixture: omitting any component strictly understates the true schedule cost.
        near_rates = {k: v * (495.0 / q17_mix.cost_exact) for k, v in mixed_rates.items()}
        q_true = lgf.price_schedule(p17_mix, near_rates)
        self.assertAlmostEqual(q_true.cost_exact, 495.0, places=2)
        lgf.check_stop_conditions(q_true)

        no_copies_panels = {
            g: {**vals, "t1_keys_read_by_later_tiers": 0}
            for g, vals in lgf.DEFAULT_PANEL_COUNTS.items()
        }
        self.assertLess(
            lgf.price_schedule(p17_mix, near_rates, panel_counts=no_copies_panels).cost_exact,
            q_true.cost_exact,
        )
        for reduced_tm in (
            lgf.ScheduleTiming(t1_exec=0, t1_max_shard=0),
            lgf.ScheduleTiming(t_bench=0.0),
            lgf.ScheduleTiming(t_slice=0.0),
            lgf.ScheduleTiming(t_pull_accept=0.0),
            lgf.ScheduleTiming(t_decide=0.0),
            lgf.ScheduleTiming(panel_barrier=False),
        ):
            self.assertLess(
                lgf.price_schedule(p17_mix, near_rates, timing=reduced_tm).cost_exact,
                q_true.cost_exact,
            )

        # Pricing a mixed-class placement with a single rate or missing class rate is refused.
        with self.assertRaises(lgf.FleetError):
            lgf.price_schedule(p17_mix, 3.0)  # type: ignore[arg-type]
        with self.assertRaises(lgf.FleetError):
            lgf.price_schedule(p17_mix, {"c_k1h": 3.0})

    def test_stop_conditions(self) -> None:
        p15 = self._one_class_placement((2, 3, 2, 4, 4))
        q_base = lgf.price_schedule(p15, {"A": 8.0})
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "run.log"

            # $501 projected cost halts and logs reason.
            q_over = lgf.price_schedule(p15, {"A": 8.0 * (501.0 / q_base.cost_exact)})
            self.assertEqual(q_over.cost, 501)
            with self.assertRaises(lgf.StopConditionError):
                lgf.check_stop_conditions(q_over, log_path=log_path)
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("budget", log_text.lower())

            # Panel wall at 2x planned + 1 second halts and logs reason.
            log_wall = Path(td) / "wall.log"
            scr_wall = q_base.panel_walls_h["screened"]
            planned = {g: q_base.panel_walls_h[g] for g in lgr.A3_GENERATORS}
            planned["screened"] = (scr_wall - (1.0 / 3600.0)) / 2.0
            with self.assertRaises(lgf.StopConditionError):
                lgf.check_stop_conditions(q_base, planned_panel_walls=planned, log_path=log_wall)
            wall_text = log_wall.read_text(encoding="utf-8")
            self.assertIn("screened", wall_text)
            self.assertIn("wall", wall_text.lower())


def _gate_rows(cell: str, gen: str, outcomes: dict[str, str]) -> list[dict[str, str]]:
    reg_by_gate = {
        "N1": "noise",
        "N2": "noise",
        "L-strong": "strong",
        "H-moderate": "moderate",
        "X-M": "moderate",
        "X-S": "strong",
        "X-N": "noise",
    }
    return [
        {"cell": cell, "generator": gen, "gate": gate, "regime": reg_by_gate[gate], "result": res}
        for gate, res in outcomes.items()
    ]


class CrossPanelVerdictTests(unittest.TestCase):
    """Piece 4: authenticated cross-panel verdicts artifact (A3 rev 11 section 6)."""

    _ALL_PASS: dict[str, str] = {
        "N1": "pass",
        "N2": "pass",
        "L-strong": "pass",
        "H-moderate": "pass",
        "X-M": "pass",
        "X-S": "pass",
        "X-N": "pass",
    }

    def test_verdict_failing_panel(self) -> None:
        cell_id = "X.l6.lin.s0.q.pr.a0.gat.d16.h1.b0.e0.u0.jnt.n0.z.t0.p0.r0"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scr = lgf.seal_panel_gate_bundle(
                base / "panel_screened",
                "T2a",
                "screened",
                _gate_rows(cell_id, "screened", self._ALL_PASS),
                machine_class_id="cls_scr",
                parity_receipt_sha256="a" * 64,
            )
            fail_nonlin = {**self._ALL_PASS, "X-M": "fail"}
            nl = lgf.seal_panel_gate_bundle(
                base / "panel_nonlin",
                "T2a",
                "nonlin",
                _gate_rows(cell_id, "nonlin", fail_nonlin),
                machine_class_id="cls_nl",
                parity_receipt_sha256="b" * 64,
            )
            res = lgf.publish_tier_verdicts(
                "T2a",
                {"screened": scr, "nonlin": nl},
                base / "verdicts_out",
                cell_applicability={cell_id: ("screened", "nonlin")},
            )
            cell_v = res.verdicts[cell_id]
            self.assertEqual(cell_v["exploratory_gates"]["X-M"], "fail")
            self.assertEqual(cell_v["exploratory_gates"]["X-S"], "pass")
            self.assertFalse(cell_v["exploratory_supported"])
            self.assertFalse(cell_v["legacy_candidate"])
            self.assertEqual(res.manifest["panels"]["screened"]["machine_class_id"], "cls_scr")
            self.assertEqual(res.manifest["panels"]["nonlin"]["parity_receipt_sha256"], "b" * 64)

    def test_verdict_missing_panel(self) -> None:
        cell_id = "X.l6.lin.s0.q.pr.a0.gat.d16.h1.b0.e0.u0.jnt.n0.z.t0.p0.r0"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scr = lgf.seal_panel_gate_bundle(
                base / "panel_screened",
                "T2a",
                "screened",
                _gate_rows(cell_id, "screened", self._ALL_PASS),
                machine_class_id="cls_scr",
                parity_receipt_sha256="a" * 64,
            )
            # nonlin panel bundle is absent -> every cross-panel gate is incomplete, never supported.
            res = lgf.publish_tier_verdicts(
                "T2a",
                {"screened": scr},
                base / "verdicts_missing",
                cell_applicability={cell_id: ("screened", "nonlin")},
            )
            cell_v = res.verdicts[cell_id]
            self.assertEqual(cell_v["status"], "incomplete")
            self.assertEqual(cell_v["exploratory_gates"]["X-M"], "incomplete")
            self.assertFalse(cell_v["exploratory_supported"])

            # Present panel with not_evaluable gate also gives incomplete and never supported.
            ne_nonlin = {**self._ALL_PASS, "X-S": "not_evaluable"}
            nl = lgf.seal_panel_gate_bundle(
                base / "panel_nonlin",
                "T2a",
                "nonlin",
                _gate_rows(cell_id, "nonlin", ne_nonlin),
                machine_class_id="cls_nl",
                parity_receipt_sha256="b" * 64,
            )
            res_ne = lgf.publish_tier_verdicts(
                "T2a",
                {"screened": scr, "nonlin": nl},
                base / "verdicts_ne",
                cell_applicability={cell_id: ("screened", "nonlin")},
            )
            self.assertEqual(res_ne.verdicts[cell_id]["exploratory_gates"]["X-S"], "incomplete")
            self.assertFalse(res_ne.verdicts[cell_id]["exploratory_supported"])

    def test_verdict_tampered_panel_and_all_pass_authentication(self) -> None:
        cell_id = "X.l6.lin.s0.q.pr.a0.gat.d16.h1.b0.e0.u0.jnt.n0.z.t0.p0.r0"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            scr = lgf.seal_panel_gate_bundle(
                base / "panel_screened",
                "T2a",
                "screened",
                _gate_rows(cell_id, "screened", self._ALL_PASS),
                machine_class_id="cls_scr",
                parity_receipt_sha256="a" * 64,
            )
            nl = lgf.seal_panel_gate_bundle(
                base / "panel_nonlin",
                "T2a",
                "nonlin",
                _gate_rows(cell_id, "nonlin", self._ALL_PASS),
                machine_class_id="cls_nl",
                parity_receipt_sha256="b" * 64,
            )
            # Clean all-pass across two distinct classes -> authenticated and exploratory_supported.
            rm_path = base / "run_manifest.json"
            rm_path.write_text(
                json.dumps({"fleet_confirm_seeds": list(lgf.FLEET_CONFIRM_SEEDS)}),
                encoding="utf-8",
            )
            ok_res = lgf.publish_tier_verdicts(
                "T2a",
                {"screened": scr, "nonlin": nl},
                base / "verdicts_ok",
                cell_applicability={cell_id: ("screened", "nonlin")},
                run_manifest_path=rm_path,
                published_seeds=lgf.FLEET_CONFIRM_SEEDS,
            )
            self.assertTrue(ok_res.verdicts[cell_id]["exploratory_supported"])
            self.assertEqual(ok_res.verdicts[cell_id]["status"], "supported")
            self.assertEqual(ok_res.manifest["fleet_confirm_seeds"], list(lgf.FLEET_CONFIRM_SEEDS))
            self.assertTrue((base / "verdicts_ok" / "verdicts_manifest.json").is_file())

            # Wrong seed set or altered recorded fleet_confirm_seeds fails verdict publication.
            with self.assertRaises(lgf.FleetError):
                lgf.publish_tier_verdicts(
                    "T2a",
                    {"screened": scr, "nonlin": nl},
                    base / "verdicts_bad_seeds",
                    cell_applicability={cell_id: ("screened", "nonlin")},
                    run_manifest_path=rm_path,
                    published_seeds=tuple(range(21, 31)),
                )
            rm_bad = base / "run_manifest_bad.json"
            rm_bad.write_text(json.dumps({"fleet_confirm_seeds": list(range(21, 31))}), encoding="utf-8")
            with self.assertRaises(lgf.FleetError):
                lgf.publish_tier_verdicts(
                    "T2a",
                    {"screened": scr, "nonlin": nl},
                    base / "verdicts_bad_rm",
                    cell_applicability={cell_id: ("screened", "nonlin")},
                    run_manifest_path=rm_bad,
                    published_seeds=lgf.FLEET_CONFIRM_SEEDS,
                )

            # Tamper 1 byte in nonlin's gate_results.json after sealing -> authentication fails, no output.
            gpath = nl / "gate_results.json"
            gpath.write_text(gpath.read_text(encoding="utf-8") + " ", encoding="utf-8")
            tampered_out = base / "verdicts_tampered"
            with self.assertRaises(lgf.FleetError):
                lgf.publish_tier_verdicts(
                    "T2a",
                    {"screened": scr, "nonlin": nl},
                    tampered_out,
                    cell_applicability={cell_id: ("screened", "nonlin")},
                )
            self.assertFalse(tampered_out.exists())


class PlanCliTests(unittest.TestCase):
    """Piece 5: offline plan CLI printing per-box commands, archive waits, and cost/wall."""

    def _write_placement_json(
        self,
        path: Path,
        counts: tuple[int, int, int, int, int],
        rates: dict[str, float],
        *,
        classes: dict[str, str] | None = None,
        t1_class: str = "A",
    ) -> Path:
        cls_map = classes or dict.fromkeys(lgr.A3_GENERATORS, "A")
        payload = {
            "t1_class": t1_class,
            "panels": {
                gen: {"machine_class": cls_map[gen], "box_count": n}
                for gen, n in zip(lgr.A3_GENERATORS, counts, strict=True)
            },
            "rates": rates,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def test_plan_cli_outputs_commands_waits_and_pricing_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p15_path = self._write_placement_json(base / "p15.json", (2, 3, 2, 4, 4), {"A": 8.0})

            out_json = io.StringIO()
            with contextlib.redirect_stdout(out_json):
                rc = lgf.main(["plan", "--placement", str(p15_path), "--json"])
            self.assertEqual(rc, 0)
            plan = json.loads(out_json.getvalue())
            self.assertEqual(plan["cost_exact"], 491.96)
            self.assertEqual(plan["wall_h"], 4.66)
            self.assertTrue(plan["stop_ok"])
            self.assertEqual(len(plan["per_box"]), 15)

            by_box = {b["box_id"]: b for b in plan["per_box"]}
            self.assertTrue(by_box["known1hop:0"]["runs_t1_whole"])
            self.assertIn("--experiment run --tier T1", by_box["known1hop:0"]["command"])
            self.assertIn("--box-id known1hop:0", by_box["known1hop:0"]["command"])
            self.assertIn("--assignment-table", by_box["known1hop:0"]["command"])
            self.assertNotIn("run-panel", by_box["known1hop:0"]["command"])
            self.assertIn("--experiment run --tier T2a", by_box["screened:2"]["command"])
            self.assertIn("--box-id screened:2", by_box["screened:2"]["command"])
            # Publisher on screened (same class as T1) waits for all 4 screened boxes + T1 box.
            scr_waits = plan["panel_publishers"]["screened"]["wait_for_archives"]
            self.assertEqual(
                set(scr_waits),
                {"screened:0", "screened:1", "screened:2", "screened:3", "known1hop:0"},
            )

            # Human-readable text output also works and exits 0.
            out_txt = io.StringIO()
            with contextlib.redirect_stdout(out_txt):
                rc_txt = lgf.main(["plan", "--placement", str(p15_path)])
            self.assertEqual(rc_txt, 0)
            txt = out_txt.getvalue()
            self.assertIn("491.96", txt)
            self.assertIn("4.66", txt)
            self.assertIn("screened:0", txt)

            # Over-budget 17-box $8/h placement exits non-zero and reports stop reason ($514.34).
            p17_path = self._write_placement_json(base / "p17.json", (3, 3, 3, 4, 4), {"A": 8.0})
            out_over = io.StringIO()
            with contextlib.redirect_stdout(out_over):
                rc_over = lgf.main(["plan", "--placement", str(p17_path), "--json"])
            self.assertNotEqual(rc_over, 0)
            over_plan = json.loads(out_over.getvalue())
            self.assertEqual(over_plan["cost_exact"], 514.34)
            self.assertFalse(over_plan["stop_ok"])
            self.assertIn("500", str(over_plan["stop_reason"]))

            # Mixed-class placement: off-class panels wait only for their own boxes (they refit T1 copies).
            mix_rates = {"c_k1h": 3.0, "c_two": 5.0, "c_false": 3.0, "c_scr": 8.0, "c_nl": 6.0}
            mix_cls = dict(zip(lgr.A3_GENERATORS, mix_rates, strict=True))
            p_mix = self._write_placement_json(
                base / "pmix.json",
                (3, 3, 3, 4, 4),
                mix_rates,
                classes=mix_cls,
                t1_class="c_two",
            )
            out_mix = io.StringIO()
            with contextlib.redirect_stdout(out_mix):
                rc_mix = lgf.main(["plan", "--placement", str(p_mix), "--json"])
            self.assertEqual(rc_mix, 0)
            mix_plan = json.loads(out_mix.getvalue())
            self.assertEqual(mix_plan["cost_exact"], 342.75)
            mix_by_box = {b["box_id"]: b for b in mix_plan["per_box"]}
            self.assertTrue(mix_by_box["twohop:0"]["runs_t1_whole"])
            self.assertTrue(mix_by_box["screened:0"]["includes_t1_copies"])
            self.assertIn("--experiment run --tier T2a", mix_by_box["screened:0"]["command"])
            self.assertNotIn("twohop:0", mix_plan["panel_publishers"]["screened"]["wait_for_archives"])

    def test_generated_fleet_command_executes_owned_keys_and_refuses_off_partition_before_fit(self) -> None:
        import shlex
        from unittest import mock

        import lg_experiment as lge

        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)
        placement = lgf.FleetPlacement(
            panels={
                "known1hop": lgf.PanelPlacement("known1hop", mc_id, 2),
                "twohop": lgf.PanelPlacement("twohop", mc_id, 1),
                "falseedge": lgf.PanelPlacement("falseedge", mc_id, 1),
                "screened": lgf.PanelPlacement("screened", mc_id, 1),
                "nonlin": lgf.PanelPlacement("nonlin", mc_id, 1),
            },
            t1_class=mc_id,
        )
        # Pick two distinct known1hop T2a keys so each box owns exactly one key.
        k1h_keys: list[lgr.FitKey] = []
        for _, entry in lgr.iter_tier("T2a"):
            if "known1hop" not in entry.generators:
                continue
            exp = lgr.expand_cell_keys(entry, generators=("known1hop",), include_controls=False)
            for fk in exp.own:
                if fk.kind == "full" and fk not in k1h_keys:
                    k1h_keys.append(fk)
                if len(k1h_keys) >= 2:
                    break
            if len(k1h_keys) >= 2:
                break
        self.assertEqual(len(k1h_keys), 2)

        table = lgf.build_assignment_table_from_keys(
            placement,
            panel_keys={"known1hop": [("T2a", 5, k1h_keys[0]), ("T2a", 5, k1h_keys[1])]},
            run_id="cli-exec-test",
            assignment_revision=1,
        )
        box0_entry = next(e for e in table.entries if e.box_id == "known1hop:0")
        box1_entry = next(e for e in table.entries if e.box_id == "known1hop:1")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            assign_path = lgf.save_assignment_table(table, base / "assignment.json")
            reloaded = lgf.load_assignment_table(assign_path)
            self.assertEqual(reloaded.table_sha256, table.table_sha256)

            plan = lgf.build_fleet_plan(
                placement, {mc_id: 1.0}, assignment_table_path=str(assign_path)
            )
            box0_row = next(b for b in plan["per_box"] if b["box_id"] == "known1hop:0")
            t2a_cmd = next(
                part.strip()
                for part in str(box0_row["command"]).split("&&")
                if "--tier T2a" in part
            )
            argv = shlex.split(t2a_cmd)[2:]
            # Adapt work dir & seeds to dev seed 5 for fast isolated CLI execution.
            argv = [
                "dev" if tok == "confirm" else (str(base / "work") if tok.startswith("$ABACUS_") else tok)
                for tok in argv
            ]
            argv.extend(["--image-id", lge.PINNED_ARM64_IMAGE_ID])

            dispatched: list[str] = []

            def _fake_workers(units: tuple[lge.WorkUnit, ...], _w: Path, **kw: object) -> lge.RunSummary:
                self.assertEqual(kw["box_id"], "known1hop:0")
                self.assertIsNotNone(kw["assignment_table"])
                dispatched.extend(lge.key_digest(u, mc_id) for u in units)
                return lge.RunSummary(len(units), 0, 0, 0, (), ())

            with mock.patch.object(lge, "run_workers", side_effect=_fake_workers):
                rc = lge.main(argv)
            self.assertEqual(rc, 0)
            self.assertEqual(dispatched, [box0_entry.key_digest])

            # Passing box 1's off-partition key to box 0 is refused BEFORE fit_cell runs.
            off_unit = lge.work_unit_for_fit_key(box1_entry.fit_key, 5, tier="T2a")
            with mock.patch.object(lge, "fit_cell") as mock_fit:
                with self.assertRaises(lgf.FleetError):
                    lge.run_work_units(
                        (off_unit,),
                        base / "work",
                        machine_class=mc,
                        assignment_table=reloaded,
                        box_id="known1hop:0",
                    )
                mock_fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
