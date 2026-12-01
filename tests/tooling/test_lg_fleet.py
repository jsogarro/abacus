"""Tests for the multi-box fleet layer (lg_fleet)."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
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


if __name__ == "__main__":
    unittest.main()
