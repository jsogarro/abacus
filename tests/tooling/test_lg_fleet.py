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
        allowed = set(sys.stdlib_module_names) | {"lg_registry", "lg_experiment"}
        forbidden_stdlib = {"urllib", "http", "socket", "ftplib", "smtplib", "ssl"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported - allowed, set())
        self.assertEqual(imported & forbidden_stdlib, set())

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

            # Wrong machine class refused.
            with self.assertRaises(lgf.FleetError):
                lgf.verify_and_import_archive(
                    sealed0.archive_path,
                    sealed0.manifest_path,
                    recv_dir,
                    table,
                    expected_class="cls_b",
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
                )

            # Valid import succeeds, and importing a duplicate archive holding the same keys fails.
            imported: set[str] = set()
            got = lgf.verify_and_import_archive(
                sealed0.archive_path,
                sealed0.manifest_path,
                recv_dir,
                table,
                expected_class="cls_a",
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
                    imported_keys=imported,
                )

            # 1-byte archive tampering fails verification.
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
            lgf.verify_and_import_archive(
                sealed1.archive_path, sealed1.manifest_path, b0_dir, table, expected_class="cls_a"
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
            imported: set[str] = set(box0_keys)
            lgf.verify_and_import_archive(
                sealed_repl.archive_path,
                sealed_repl.manifest_path,
                host0,
                table,
                expected_class="cls_a",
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
                    ledger=ledger,
                )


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
        # Section 9 one-class worked numbers.
        q17 = lgf.price_schedule(self._one_class_placement((3, 3, 3, 4, 4)), {"A": 8.0})
        self.assertEqual(q17.cost, 487)
        self.assertEqual(q17.wall_h, 3.75)
        self.assertEqual(q17.boxes, 17)
        lgf.check_stop_conditions(q17)

        q20 = lgf.price_schedule(self._one_class_placement((3, 4, 3, 5, 5)), {"A": 8.0})
        self.assertEqual(q20.cost, 514)
        self.assertEqual(q20.wall_h, 3.31)
        with self.assertRaises(lgf.StopConditionError):
            lgf.check_stop_conditions(q20)

        q25 = lgf.price_schedule(self._one_class_placement((4, 5, 4, 6, 6)), {"A": 3.0})
        self.assertEqual(q25.cost, 210)
        self.assertEqual(q25.wall_h, 2.87)
        self.assertEqual(round(q25.wall_h, 1), 2.9)
        lgf.check_stop_conditions(q25)

        # Section 9 five-class mixed-rate worked numbers (T1 on twohop's class).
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
        self.assertEqual(q12_mix.cost, 297)
        self.assertEqual(q12_mix.wall_h, 5.09)
        self.assertEqual(round(q12_mix.wall_h, 1), 5.1)

        p17_mix = lgf.FleetPlacement(
            panels={
                g: lgf.PanelPlacement(g, cls_map[g], n)
                for g, n in zip(lgr.A3_GENERATORS, (3, 3, 3, 4, 4), strict=True)
            },
            t1_class="c_two",
        )
        q17_mix = lgf.price_schedule(p17_mix, mixed_rates)
        self.assertEqual(q17_mix.cost, 325)
        self.assertEqual(round(q17_mix.wall_h, 1), 3.8)

        # Near-$500 mixed-rate fixture (~$495): omitting off-class T1 copies, T1 3,400 execs,
        # or billed benchmark wait each understates the true schedule cost.
        near_rates = {k: v * (495.0 / 325.0) for k, v in mixed_rates.items()}
        q_true = lgf.price_schedule(p17_mix, near_rates)
        self.assertEqual(q_true.cost, 495)
        lgf.check_stop_conditions(q_true)

        no_copies_panels = {
            g: {**vals, "t1_keys_read_by_later_tiers": 0}
            for g, vals in lgf.DEFAULT_PANEL_COUNTS.items()
        }
        q_no_copies = lgf.price_schedule(p17_mix, near_rates, panel_counts=no_copies_panels)
        self.assertLess(q_no_copies.cost_exact, q_true.cost_exact)

        q_no_t1 = lgf.price_schedule(
            p17_mix, near_rates, timing=lgf.ScheduleTiming(t1_exec=0, t1_max_shard=0)
        )
        self.assertLess(q_no_t1.cost_exact, q_true.cost_exact)

        q_no_bench = lgf.price_schedule(
            p17_mix, near_rates, timing=lgf.ScheduleTiming(t_bench=0.0)
        )
        self.assertLess(q_no_bench.cost_exact, q_true.cost_exact)

        # Pricing a mixed-class placement with a single rate or missing class rate is refused.
        with self.assertRaises(lgf.FleetError):
            lgf.price_schedule(p17_mix, 3.0)  # type: ignore[arg-type]
        with self.assertRaises(lgf.FleetError):
            lgf.price_schedule(p17_mix, {"c_k1h": 3.0})

    def test_stop_conditions(self) -> None:
        p17 = self._one_class_placement((3, 3, 3, 4, 4))
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "run.log"

            # $501 projected cost halts and logs reason.
            q_over = lgf.price_schedule(p17, {"A": 8.0 * (501.0 / 487.0)})
            self.assertEqual(q_over.cost, 501)
            with self.assertRaises(lgf.StopConditionError):
                lgf.check_stop_conditions(q_over, log_path=log_path)
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("budget", log_text.lower())

            # Panel wall at 2x planned + 1 second halts and logs reason.
            log_wall = Path(td) / "wall.log"
            q_ok = lgf.price_schedule(p17, {"A": 8.0})
            scr_wall = q_ok.panel_walls_h["screened"]
            planned = {g: q_ok.panel_walls_h[g] for g in lgr.A3_GENERATORS}
            planned["screened"] = (scr_wall - (1.0 / 3600.0)) / 2.0
            with self.assertRaises(lgf.StopConditionError):
                lgf.check_stop_conditions(q_ok, planned_panel_walls=planned, log_path=log_wall)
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
            ok_res = lgf.publish_tier_verdicts(
                "T2a",
                {"screened": scr, "nonlin": nl},
                base / "verdicts_ok",
                cell_applicability={cell_id: ("screened", "nonlin")},
            )
            self.assertTrue(ok_res.verdicts[cell_id]["exploratory_supported"])
            self.assertEqual(ok_res.verdicts[cell_id]["status"], "supported")
            self.assertTrue((base / "verdicts_ok" / "verdicts_manifest.json").is_file())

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
            p17_path = self._write_placement_json(base / "p17.json", (3, 3, 3, 4, 4), {"A": 8.0})

            out_json = io.StringIO()
            with contextlib.redirect_stdout(out_json):
                rc = lgf.main(["plan", "--placement", str(p17_path), "--json"])
            self.assertEqual(rc, 0)
            plan = json.loads(out_json.getvalue())
            self.assertEqual(plan["cost"], 487)
            self.assertEqual(plan["wall_h"], 3.75)
            self.assertTrue(plan["stop_ok"])
            self.assertEqual(len(plan["per_box"]), 17)

            by_box = {b["box_id"]: b for b in plan["per_box"]}
            self.assertTrue(by_box["known1hop:0"]["runs_t1_whole"])
            self.assertIn("--run-t1-whole", by_box["known1hop:0"]["command"])
            self.assertIn("--panel screened", by_box["screened:2"]["command"])
            self.assertIn("--box-index 2 --box-count 4", by_box["screened:2"]["command"])
            # Publisher on screened (same class as T1) waits for all 4 screened boxes + T1 box.
            scr_waits = plan["panel_publishers"]["screened"]["wait_for_archives"]
            self.assertEqual(
                set(scr_waits),
                {"screened:0", "screened:1", "screened:2", "screened:3", "known1hop:0"},
            )

            # Human-readable text output also works and exits 0.
            out_txt = io.StringIO()
            with contextlib.redirect_stdout(out_txt):
                rc_txt = lgf.main(["plan", "--placement", str(p17_path)])
            self.assertEqual(rc_txt, 0)
            txt = out_txt.getvalue()
            self.assertIn("$487", txt)
            self.assertIn("3.75", txt)
            self.assertIn("screened:0", txt)

            # Over-budget 20-box $8/h placement exits non-zero and reports stop reason ($514).
            p20_path = self._write_placement_json(base / "p20.json", (3, 4, 3, 5, 5), {"A": 8.0})
            out_over = io.StringIO()
            with contextlib.redirect_stdout(out_over):
                rc_over = lgf.main(["plan", "--placement", str(p20_path), "--json"])
            self.assertNotEqual(rc_over, 0)
            over_plan = json.loads(out_over.getvalue())
            self.assertEqual(over_plan["cost"], 514)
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
            self.assertEqual(mix_plan["cost"], 325)
            mix_by_box = {b["box_id"]: b for b in mix_plan["per_box"]}
            self.assertTrue(mix_by_box["twohop:0"]["runs_t1_whole"])
            self.assertTrue(mix_by_box["screened:0"]["includes_t1_copies"])
            self.assertIn("--include-t1-copies", mix_by_box["screened:0"]["command"])
            self.assertNotIn("twohop:0", mix_plan["panel_publishers"]["screened"]["wait_for_archives"])


if __name__ == "__main__":
    unittest.main()
