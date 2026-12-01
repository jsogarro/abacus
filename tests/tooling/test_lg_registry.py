"""Tests for the Amendment A3 generated factorial registry (lg_registry)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[2]
DIAG_DIR = PROJECT / "scripts" / "diagnostics"
if str(DIAG_DIR) not in sys.path:
    sys.path.insert(0, str(DIAG_DIR))

import lg_experiment as lge  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_registry as lgr  # noqa: E402

_EXPECTED_ID_LIST_SHA256 = "9b4ca96ef8ffac1924a379ded0c3c4376723c6f78ed9d358d8c4e18fb04861bf"

_EXPECTED_TIER_COUNTS: dict[str, dict[str, object]] = {
    "T1": {
        "cells": 29,
        "neural_cells": 28,
        "gross": 4120,
        "unique": 3370,
        "reused": 0,
        "incremental": 3400,
        "executed_per_plan": 3400,
        "incremental_by_kind": {"cut": 160, "full": 2190, "head": 120, "inner": 900},
        "incremental_by_generator": {
            "known1hop": 900,
            "twohop": 1150,
            "falseedge": 810,
            "screened": 510,
            "nonlin": 0,
        },
        "executed_by_generator": {
            "known1hop": 900,
            "twohop": 1180,
            "falseedge": 810,
            "screened": 510,
            "nonlin": 0,
        },
    },
    "T2a": {
        "cells": 1800,
        "cells_new": 1778,
        "gross": 658800,
        "unique": 276150,
        "reused": 2770,
        "incremental": 273380,
        "incremental_control_only": 30,
        "incremental_control_only_head": 30,
        "incremental_by_kind": {"cut": 16640, "full": 113610, "head": 30, "inner": 143100},
        "incremental_by_generator": {
            "known1hop": 15540,
            "twohop": 80600,
            "falseedge": 15540,
            "screened": 80670,
            "nonlin": 81030,
        },
    },
    "T2b": {
        "cells": 2520,
        "cells_new": 2520,
        "gross": 1180800,
        "unique": 637610,
        "reused": 11300,
        "incremental": 626310,
        "incremental_control_only": 0,
        "incremental_control_only_head": 0,
        "incremental_by_kind": {"full": 278310, "inner": 348000},
        "incremental_by_generator": {
            "known1hop": 64710,
            "twohop": 75600,
            "falseedge": 75600,
            "screened": 205200,
            "nonlin": 205200,
        },
    },
    "T3": {
        "cells": 4096,
        "design_rows": 4096,
        "distinct_canonical_cells": 4096,
        "cells_new": 4094,
        "xs_rows_with_derived_xr": 1024,
        "gross": 1382400,
        "unique": 1467180,
        "reused": 13320,
        "incremental": 1453860,
        "incremental_control_only": 71790,
        "incremental_control_only_head": 150,
        "incremental_matched_v1_by_generator": {
            "known1hop": 1860,
            "twohop": 7920,
            "falseedge": 2820,
            "screened": 29520,
            "nonlin": 29520,
        },
        "incremental_by_kind": {"full": 685710, "head": 150, "inner": 768000},
        "incremental_by_generator": {
            "known1hop": 278280,
            "twohop": 284370,
            "falseedge": 279270,
            "screened": 305970,
            "nonlin": 305970,
        },
    },
    "T4a": {
        "cells": 36,
        "cells_new": 36,
        "gross": 5400,
        "unique": 6960,
        "reused": 3090,
        "incremental": 3870,
        "incremental_by_kind": {"full": 3570, "gonly": 300},
        "incremental_by_generator": {
            "known1hop": 690,
            "twohop": 780,
            "falseedge": 780,
            "screened": 810,
            "nonlin": 810,
        },
    },
}

_EXPECTED_PANELS: dict[str, dict[str, int]] = {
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


class RegistryImportsAndIdentityTests(unittest.TestCase):
    """Verify independence from model internals, canonical naming, and hashing."""

    def test_lg_registry_imports_only_stdlib_and_numpy(self) -> None:
        src = (DIAG_DIR / "lg_registry.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        allowed = set(sys.stdlib_module_names) | {"numpy"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = imported - allowed
        self.assertEqual(forbidden, set(), f"disallowed imports in lg_registry.py: {forbidden}")

    def test_canonical_strings_collapses_and_tuple_ids(self) -> None:
        v1_str = "X.tcn.mlp.s0.c.pr.a0.gat.d16.h1.b0.e0.u0.jnt.n0.z.t0.p0.r0"
        p11_str = "X.l6.lin.s0.t.x.a1.gat.d16.h1.b0.e0.u0.jnt.n0.z.t0.p0.r0"
        self.assertEqual(lgr.canonical_string(lgr.V1), v1_str)
        self.assertEqual(lgr.canonical_string(lgr.P11), p11_str)
        self.assertEqual(lgr.canonical_string(lgr.V1, sample_size=218), f"{v1_str}@b218")
        self.assertEqual(lgr.canonical_string(lgr.V1, sample_size=436), f"{v1_str}@b436")
        self.assertEqual(
            lgr.tuple_id(v1_str), hashlib.sha256(v1_str.encode("utf-8")).hexdigest()
        )
        self.assertEqual(len(lgr.tuple_id(v1_str)), 64)

        c1_raw = lgr.make_levels(G="c", N="x", B="b2")
        self.assertEqual(lgr.canonicalize(c1_raw)["N"], "pr")
        self.assertEqual(lgr.canonicalize(c1_raw)["B"], "b0")
        self.assertEqual(lgr.level_not_run(c1_raw), ("N", "B"))

        c2_raw = lgr.make_levels(G="zero", N="x", AB="a1", SC="gv2", H="h2c", B="b2", EA="e1", EW="u1", TC="t1")
        c2_can = lgr.canonicalize(c2_raw)
        for fac in ("N", "AB", "SC", "H", "B", "EA", "EW", "TC"):
            self.assertEqual(c2_can[fac], lgr.V1[fac])
        self.assertEqual(set(lgr.level_not_run(c2_raw)), {"N", "AB", "SC", "H", "B", "EA", "EW", "TC"})

        c3_raw = lgr.make_levels(G="t", N="x", AB="a1", SC="sig")
        self.assertEqual(lgr.level_not_run(c3_raw), ("N", "AB"))

        c4_raw = lgr.make_levels(G="t", AB="a1", SC="mean", EA="e1")
        self.assertEqual(lgr.level_not_run(c4_raw), ("AB", "EA"))

        c5_raw = lgr.make_levels(R="gam", I="i3")
        self.assertEqual(lgr.canonicalize(c5_raw)["I"], "z")
        self.assertEqual(lgr.level_not_run(c5_raw), ("I",))

    def test_t1_matches_lg_models_registry_and_registry_sha256_covers_inputs(self) -> None:
        t1_entries = [cell for _, cell in lgr.iter_tier("T1")]
        self.assertEqual([c.name for c in t1_entries], [s.name for s in lgm.REGISTRY])
        for entry, spec in zip(t1_entries, lgm.REGISTRY, strict=True):
            self.assertEqual(entry.status, spec.status)
            self.assertEqual(entry.generators, spec.generators)

        t1_sha = lgm.registry_sha256()
        app_sha = lge.applicability_sha256()
        h1 = lgr.registry_sha256(t1_registry_sha=t1_sha, t1_applicability_sha=app_sha)
        h2 = lgr.registry_sha256(t1_registry_sha=t1_sha, t1_applicability_sha=app_sha)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)
        self.assertNotEqual(h1, lgr.registry_sha256(t1_registry_sha="0" * 64, t1_applicability_sha=app_sha))
        self.assertNotEqual(h1, lgr.registry_sha256(t1_registry_sha=t1_sha, t1_applicability_sha="0" * 64))
        self.assertTrue(lgr.A3_I3_B2)
        self.assertNotEqual(
            h1, lgr.registry_sha256(t1_registry_sha=t1_sha, t1_applicability_sha=app_sha, i3_at_b2=False)
        )
        self.assertNotEqual(
            h1,
            lgr.registry_sha256(
                t1_registry_sha=t1_sha,
                t1_applicability_sha=app_sha,
                generation_version="mutated-version",
            ),
        )


class FitKeyAndApplicabilityTests(unittest.TestCase):
    """Pin fit-key expansion, cuts, controls, and cross-generator isolation."""

    def test_hand_enumerated_fixtures_and_t1_repeat_key(self) -> None:
        t1_entries = {c.name: c for _, c in lgr.iter_tier("T1")}
        t1_base_keys = {
            k.base_key()
            for entry in t1_entries.values()
            for k in lgr.expand_cell_keys(entry, include_controls=False).all_keys()
        }
        g20_twohop = lgr.expand_cell_keys(
            t1_entries["G20"], generators=("twohop",), include_controls=False
        )
        a00_twohop = lgr.expand_cell_keys(
            t1_entries["A00"], generators=("twohop",), include_controls=False
        )
        self.assertTrue(all(k.repeat == 1 for k in g20_twohop.own))
        self.assertEqual(len(g20_twohop.own), 3)
        self.assertEqual(
            {k.base_key() for k in g20_twohop.own},
            {k.base_key() for k in a00_twohop.own},
        )

        # Hand fixture (A3 section 11): v1 at G=m and its xs twin on twohop strong with T2a cuts.
        a = lgr.make_levels(G="m")
        b = lgr.make_levels(G="m", S="xs")
        gross = 0
        keys: set[lgr.FitKey] = set()
        for lv in (a, b):
            cuts = lgr.t2a_cuts(lv, "twohop", "strong")
            exp = lgr.cell_fit_keys(lv, "twohop", "strong", sample_size=109, cuts=cuts)
            assert exp is not None
            gross += len(exp[0]) + len(exp[1])
            keys.update(exp[0])
            keys.update(exp[1])
        self.assertEqual(gross, 11)
        self.assertEqual(len(keys), 8)
        self.assertEqual(keys - t1_base_keys, set())

        rand_xs = lgr.cell_fit_keys(lgr.make_levels(G="rand", S="xs"), "known1hop", "strong")
        assert rand_xs is not None
        self.assertEqual(len(rand_xs[0]), lgr.DRAWS * lgr.XFIT_FOLDS)
        self.assertIsNone(lgr.cell_fit_keys(lgr.make_levels(G="q"), "twohop", "strong"))

        nc1_key = lgr.cell_fit_keys(
            lgr.make_levels(G="m"), "known1hop", "strong", sample_size=109, cuts=("NC1",)
        )
        none_key = lgr.cell_fit_keys(lgr.make_levels(G="none"), "known1hop", "strong")
        assert nc1_key is not None and none_key is not None
        self.assertEqual(nc1_key[1][0], none_key[0][0])

    def test_controls_cuts_and_applicability_a3(self) -> None:
        self.assertEqual(lgr.primary_control_for("known1hop"), "A00")
        self.assertEqual(lgr.primary_control_for("falseedge"), "A00")
        self.assertEqual(lgr.primary_control_for("twohop"), "G00")
        self.assertEqual(lgr.primary_control_for("screened"), "G00")
        self.assertEqual(lgr.primary_control_for("nonlin"), "G00")

        t2a_by_g = {}
        for _, cell in lgr.iter_tier("T2a"):
            g = cell.levels["G"]
            if g not in t2a_by_g and cell.levels["S"] == "xs":
                t2a_by_g[g] = cell

        self.assertEqual(lgr.required_cuts_for(t2a_by_g["q"], "twohop", "strong"), ())
        self.assertEqual(lgr.required_cuts_for(t2a_by_g["c"], "twohop", "strong"), ("NC1",))
        self.assertEqual(lgr.required_cuts_for(t2a_by_g["m"], "twohop", "strong"), ("NC1", "NC2"))
        self.assertEqual(lgr.required_cuts_for(t2a_by_g["t"], "twohop", "strong"), ("NC1", "NC2"))

        # An xs cell's cut row reads its s0 base cell's cut key.
        exp_xs = lgr.expand_cell_keys(t2a_by_g["m"], generators=("twohop",), include_controls=False)
        base_m = next(
            c
            for _, c in lgr.iter_tier("T2a")
            if c.levels["S"] == "s0"
            and all(c.levels[k] == t2a_by_g["m"].levels[k] for k in lgr.FACTOR_ORDER if k != "S")
        )
        exp_base = lgr.expand_cell_keys(base_m, generators=("twohop",), include_controls=False)
        self.assertEqual(set(exp_xs.cuts), set(exp_base.cuts))
        self.assertEqual(len(exp_xs.cuts), 2)

        app_q = lgr.applicability_for_cell(t2a_by_g["q"])
        self.assertEqual(app_q["status"], "exploratory")
        self.assertFalse(app_q["legacy_candidate"])
        self.assertEqual(app_q["generators"]["twohop"], "not_applicable")
        self.assertEqual(app_q["generators"]["screened"], "applicable")
        self.assertEqual(app_q["generators"]["nonlin"], "applicable")
        self.assertEqual(app_q["gates"]["Path"], "not_applicable")
        self.assertEqual(app_q["gates"]["Bypass"], "not_applicable")

        _, t3_cell = next(lgr.iter_tier("T3"))
        app_t3 = lgr.applicability_for_cell(t3_cell)
        self.assertFalse(app_t3["legacy_candidate"])
        self.assertEqual(app_t3["gates"]["Path"], "not_run")
        self.assertEqual(app_t3["gates"]["Bypass"], "not_run")
        self.assertEqual(lgr.required_cuts_for(t3_cell, "twohop", "strong"), ())

    def test_no_fit_key_is_shared_across_generators(self) -> None:
        keys_by_gen: dict[str, set[lgr.FitKey]] = {g: set() for g in lgr.A3_GENERATORS}
        for tier in (*lgr.EXECUTABLE_TIERS, *lgr.A3_BASE_TIERS):
            for _, cell in lgr.iter_tier(tier):
                for gen in cell.generators:
                    exp = lgr.expand_cell_keys(
                        cell, generators=(gen,), include_controls=(tier != "T1")
                    )
                    for key in exp.all_keys():
                        self.assertEqual(key.generator, gen)
                        keys_by_gen[gen].add(key.base_key())
        gens = list(keys_by_gen)
        for i, g1 in enumerate(gens):
            for g2 in gens[i + 1 :]:
                self.assertEqual(
                    keys_by_gen[g1] & keys_by_gen[g2],
                    set(),
                    f"fit keys shared between {g1} and {g2}",
                )


class CountsStrengthAndEnumerationTests(unittest.TestCase):
    """Pin section 0/5 counts, T3 strength 4, deterministic head/tail IDs, and tier ceiling."""

    def test_t3_masks_verify_strength_4_and_strata(self) -> None:
        cols = lgr.t3_design_columns()
        facs = tuple(lgr.T3_MASKS)
        all_rows = list(range(4096))
        self.assertTrue(lgr.verify_t3_strength(cols, all_rows, facs, 4))

        tiered_rows = [i for i in range(4096) if int(cols["GN"][i]) >= 2]
        self.assertEqual(len(tiered_rows), 2048)
        rest = tuple(f for f in facs if f != "GN")
        self.assertTrue(lgr.verify_t3_strength(cols, tiered_rows, rest, 2))
        self.assertTrue(lgr.verify_t3_strength(cols, tiered_rows, rest, 3))
        self.assertFalse(lgr.verify_t3_strength(cols, tiered_rows, rest, 4))

        nosig_rows = [i for i in range(4096) if int(cols["SC"][i]) != 3]
        self.assertEqual(len(nosig_rows), 3072)
        non_sc = tuple(f for f in facs if f != "SC")
        self.assertTrue(lgr.verify_t3_strength(cols, nosig_rows, non_sc, 2))
        self.assertTrue(lgr.verify_t3_strength(cols, nosig_rows, non_sc, 3))

    def test_section_0_and_5_counts_match_a3_count_out_per_tier_and_generator(self) -> None:
        report = lgr.count_tiers()
        for tier_name, expected in _EXPECTED_TIER_COUNTS.items():
            actual = report[tier_name]
            for field, val in expected.items():
                self.assertEqual(
                    actual[field],
                    val,
                    f"{tier_name}.{field}: got {actual[field]!r}, expected {val!r}",
                )
        self.assertEqual(report["T4b@218"]["incremental"], 886260)
        self.assertEqual(report["T4b@436"]["incremental"], 886260)
        self.assertEqual(report["T4c@218"]["incremental"], 1457730)
        self.assertEqual(report["T4c@436"]["incremental"], 1457730)
        self.assertEqual(sum(report["T3"]["incremental_matched_v1_by_generator"].values()), 71640)
        self.assertEqual(report["T4d"]["canonical_cells_full_factorial"], 103902912)
        self.assertEqual(report["T4d"]["earlier_tier_cells"], 8453)
        self.assertEqual(report["T4d"]["remaining_per_sample_size"], 103894459)
        self.assertEqual(report["T4d"]["sample_sizes"], 3)
        self.assertEqual(report["panels"], _EXPECTED_PANELS)
        self.assertEqual(
            report["cumulative_incremental_B109"],
            {"T1": 3400, "T2a": 276780, "T2b": 903090, "T3": 2356950, "T4a": 2360820},
        )
        self.assertEqual(report["id_count"], 8453)
        self.assertEqual(report["id_list_sha256"], _EXPECTED_ID_LIST_SHA256)

        # Narrow I3 (i3_at_b2=False) adds back 480 fits to T3 without changing the canonical ID list.
        report_narrow = lgr.count_tiers(i3_at_b2=False)
        self.assertEqual(report_narrow["T3"]["incremental"], 1453860 + 480)
        self.assertEqual(report_narrow["cumulative_incremental_B109"]["T4a"], 2361300)
        self.assertEqual(report_narrow["id_list_sha256"], _EXPECTED_ID_LIST_SHA256)

    def test_first_and_last_1000_ids_deterministic_and_restart_cursor(self) -> None:
        for tier in lgr.ALL_TIERS:
            total = lgr.tier_size(tier)
            self.assertGreater(total, 0)
            n = min(1000, total)

            first_a = [(idx, c.tuple_id, c.canonical_str) for idx, c in lgr.iter_tier_slice(tier, 0, n)]
            first_b = [(idx, c.tuple_id, c.canonical_str) for idx, c in lgr.iter_tier_slice(tier, 0, n)]
            self.assertEqual(first_a, first_b)
            self.assertEqual([x[0] for x in first_a], list(range(n)))

            tail_start = total - n
            last_a = [
                (idx, c.tuple_id, c.canonical_str) for idx, c in lgr.iter_tier_slice(tier, tail_start, n)
            ]
            last_b = [
                (idx, c.tuple_id, c.canonical_str) for idx, c in lgr.iter_tier_slice(tier, tail_start, n)
            ]
            self.assertEqual(last_a, last_b)
            self.assertEqual([x[0] for x in last_a], list(range(tail_start, total)))

            # Restart cursor mid-head reproduces the exact same slice.
            if n >= 20:
                mid = 13
                resumed = [
                    (idx, c.tuple_id, c.canonical_str)
                    for idx, c in lgr.iter_tier_slice(tier, mid, n - mid)
                ]
                self.assertEqual(resumed, first_a[mid:])

        # T4d exact size, shell order, and zero overlap with T1-T4a.
        self.assertEqual(lgr.tier_size("T4d"), 3 * 103894459)
        earlier_ids = lgr.earlier_tier_canonical_strings()
        self.assertEqual(len(earlier_ids), 8453)
        t4d_head = [c for _, c in lgr.iter_tier_slice("T4d", 0, 1000)]
        t4d_tail = [c for _, c in lgr.iter_tier_slice("T4d", lgr.tier_size("T4d") - 1000, 1000)]
        self.assertTrue(all(c.sample_size == 109 and not c.executable for c in t4d_head))
        self.assertTrue(all(c.sample_size == 436 and not c.executable for c in t4d_tail))
        self.assertTrue(all(c.canonical_str not in earlier_ids for c in t4d_head))
        dists = [lgr.anchor_distance(c.levels) for c in t4d_head]
        self.assertEqual(dists, sorted(dists))
        self.assertGreaterEqual(dists[0], 2)
        tail_dists = [lgr.anchor_distance(c.levels) for c in t4d_tail]
        self.assertEqual(tail_dists, sorted(tail_dists))

        def _lex_key(cell: lgr.CellEntry) -> tuple[int, tuple[int, ...]]:
            return (
                lgr.anchor_distance(cell.levels),
                tuple(lgr.FACTORS[f].index(cell.levels[f]) for f in lgr.FACTOR_ORDER),
            )

        for sample in (t4d_head, t4d_tail):
            lex_keys = [_lex_key(c) for c in sample]
            self.assertEqual(lex_keys, sorted(lex_keys))
            self.assertEqual(len(set(lex_keys)), len(lex_keys))
            for cell in sample[:20]:
                self.assertEqual(lgr.canonicalize(cell.levels), dict(cell.levels))

        # T4d chunks of 512 cells align with iter_tier_slice.
        chunk0 = next(lgr.iter_t4d_chunks(chunk_size=512, start_index=0))
        self.assertEqual(len(chunk0), 512)
        self.assertEqual(
            [c.canonical_str for _, c in chunk0],
            [c.canonical_str for c in t4d_head[:512]],
        )

    def test_queue_tier_ceiling_excludes_a3_and_replication_tiers(self) -> None:
        self.assertEqual(lgr.EXECUTABLE_TIERS, ("T1", "PkgH", "PkgH-B", "PkgJ"))
        for tier in lgr.EXECUTABLE_TIERS:
            _, cell = next(lgr.iter_tier(tier))
            self.assertTrue(cell.executable)
            if tier == "PkgH-B":
                self.assertIn(cell.sample_size, (218, 436))
            else:
                self.assertEqual(cell.sample_size, 109)

        non_exec_tiers = ("A4-Rep", "T2a", "T2b", "T3", "T4a", "T4b", "T4c", "T4d")
        for tier in non_exec_tiers:
            _, cell = next(lgr.iter_tier(tier))
            self.assertFalse(cell.executable)
            with self.assertRaises(ValueError):
                lgr.build_executable_queue(tiers=(tier,))

        queue = lgr.build_executable_queue()
        expected_len = sum(lgr.tier_size(t) for t in lgr.EXECUTABLE_TIERS)
        self.assertEqual(len(queue), expected_len)
        self.assertTrue(all(c.executable and c.tier in lgr.EXECUTABLE_TIERS for _, c in queue))
        self.assertTrue(
            all(
                (c.sample_size in (218, 436) if c.tier == "PkgH-B" else c.sample_size == 109)
                for _, c in queue
            )
        )
        encoded = json.dumps(dict(lgr.APPLICABILITY_A3), sort_keys=True)
        self.assertIn("T2a", encoded)


class A4PackageTiersAndReplicationTests(unittest.TestCase):
    """Amendment A4 package tiers (PkgH, PkgH-B, PkgJ), pinned counts, and A4-Rep guard."""

    def test_pkg_h_pkg_h_b_and_pkg_j_cells_ordering_and_hstar_identity(self) -> None:
        self.assertEqual(
            lgr.canonical_string(lgr.HSTAR),
            "X.l1.lin.s0.t.x.a1.gat.d16.h1.b2.e1.u0.rjt.n0.z.t0.p0.r0",
        )
        h_named = lgr.package_h_named_cells()
        j_named = lgr.package_j_named_cells()
        self.assertEqual(len(h_named), 84)
        self.assertIn("H24.xs", h_named)
        self.assertIn("H*~zero", h_named)
        self.assertEqual(lgr.tier_size("PkgH"), 62)
        self.assertEqual(lgr.tier_size("PkgH-B"), 12)
        self.assertEqual(len(j_named), 248)
        self.assertIn("v1.AN=rjt~zero", j_named)
        self.assertEqual(lgr.tier_size("PkgJ"), 97)

        for sid, names in lgr.A4_COVERAGE.items():
            pool = h_named if sid.startswith("H") else j_named
            self.assertTrue(all(n in pool for n in names), f"missing coverage for {sid}: {names}")

        pkg_h = [c for _, c in lgr.iter_tier("PkgH")]
        self.assertEqual(pkg_h[0].canonical_str, lgr.canonical_string(lgr.HSTAR))
        self.assertTrue(all(c.status == "exploratory" and c.executable for c in pkg_h))
        app_h0 = lgr.applicability_for_cell(pkg_h[0])
        self.assertFalse(app_h0["legacy_candidate"])
        self.assertEqual(app_h0["gates"]["Path"], "not_run")
        self.assertEqual(app_h0["gates"]["Bypass"], "not_run")

        pkg_hb = [c for _, c in lgr.iter_tier("PkgH-B")]
        a11t = lgr.make_levels(E="l6", R="lin", G="t")
        expected_hb = [
            lgr.canonical_string(lgr.canonicalize(cc), sample_size=b)
            for b in (218, 436)
            for base in (lgr.HSTAR, lgr.V1, a11t)
            for cc in (base, lgr.make_levels(base, G="zero"))
        ]
        self.assertEqual([c.canonical_str for c in pkg_hb], expected_hb)

        pkg_j = [c for _, c in lgr.iter_tier("PkgJ")]
        self.assertEqual(len({c.canonical_str for c in pkg_j}), 97)
        self.assertTrue(all(c.status == "exploratory" and c.executable for c in pkg_j))

    def test_a4_counts_pinned_per_package_generator_and_a3_reuse(self) -> None:
        rep = lgr.count_a4_packages()
        self.assertEqual(rep["T1"]["incremental"], 3400)
        self.assertEqual(rep["T1"]["unique"], 3370)
        self.assertEqual(
            rep["T1"]["executed_by_generator"],
            {"known1hop": 900, "twohop": 1180, "falseedge": 810, "screened": 510, "nonlin": 0},
        )

        self.assertEqual(rep["PkgH"]["cells"], 62)
        self.assertEqual(rep["PkgH"]["named_cells"], 84)
        self.assertEqual(rep["PkgH"]["cells_also_in_T1"], 3)
        self.assertEqual(rep["PkgH"]["gross"], 10710)
        self.assertEqual(rep["PkgH"]["unique"], 11790)
        self.assertEqual(rep["PkgH"]["reused"], 640)
        self.assertEqual(rep["PkgH"]["incremental"], 11150)
        self.assertEqual(rep["PkgH"]["incremental_control_only"], 1550)
        self.assertEqual(rep["PkgH"]["incremental_control_only_head"], 180)
        self.assertEqual(
            rep["PkgH"]["incremental_matched_v1_by_generator"],
            {"known1hop": 140, "twohop": 240, "falseedge": 150, "screened": 390, "nonlin": 450},
        )
        self.assertEqual(rep["PkgH"]["incremental_by_kind"], {"full": 9470, "head": 180, "inner": 1500})
        self.assertEqual(
            rep["PkgH"]["incremental_by_generator"],
            {"known1hop": 1970, "twohop": 2160, "falseedge": 1980, "screened": 2430, "nonlin": 2610},
        )

        self.assertEqual(rep["PkgH-B"]["cells"], 12)
        self.assertEqual(rep["PkgH-B"]["incremental"], 3180)
        self.assertEqual(rep["PkgH-B"]["by_B"], {218: 1590, 436: 1590})

        self.assertEqual(rep["PkgJ"]["cells"], 97)
        self.assertEqual(rep["PkgJ"]["named_cells"], 248)
        self.assertEqual(rep["PkgJ"]["cells_also_in_T1"], 10)
        self.assertEqual(rep["PkgJ"]["cells_also_in_PkgH"], 7)
        self.assertEqual(rep["PkgJ"]["gross"], 14910)
        self.assertEqual(rep["PkgJ"]["unique"], 14720)
        self.assertEqual(rep["PkgJ"]["reused"], 2640)
        self.assertEqual(rep["PkgJ"]["incremental"], 12080)
        self.assertEqual(rep["PkgJ"]["incremental_control_only"], 1950)
        self.assertEqual(rep["PkgJ"]["incremental_control_only_head"], 0)
        self.assertEqual(rep["PkgJ"]["incremental_by_kind"], {"full": 12080})
        self.assertEqual(
            rep["PkgJ"]["incremental_by_generator"],
            {"known1hop": 990, "twohop": 2000, "falseedge": 1220, "screened": 3860, "nonlin": 4010},
        )
        self.assertEqual(rep["PkgJ"]["reads_from_PkgH"], 1550)
        self.assertEqual(rep["PkgJ"]["independent_refit_share"], 0.1283)
        self.assertEqual(rep["PkgJ"]["dependency_reads_from_B_block"], 3180)
        self.assertEqual(
            rep["PkgJ_dependencies"],
            {
                "from_PkgH_B109": 2000,
                "from_B_block": 3180,
                "size_reference_keys_not_in_J_cells": 450,
                "independent_refit_share": 0.4288,
            },
        )

        self.assertEqual(
            rep["replication_ceiling"],
            {"B109_union": 24320, "B_block": 3180, "total": 27500, "of_which_from_T1_on_11_20": 1090},
        )
        self.assertEqual(rep["A4_total_incremental_incl_T1"], 29810)
        self.assertEqual(
            rep["A3_fleet_reuse_same_class"],
            {
                "T2a": 1710,
                "T2b": 5500,
                "T3": 3300,
                "T4a": 990,
                "total": 11500,
                "package_keys_outside_A3_T1_T4a": 14910,
            },
        )
        self.assertEqual(rep["A3_T1_T4a_check"], 2360820)

    def test_replication_tier_refuses_execution_without_sealed_lead_list(self) -> None:
        self.assertEqual(lgr.REPLICATION_SEEDS, tuple(range(21, 31)))
        rep_cells = [c for _, c in lgr.iter_tier("A4-Rep")]
        self.assertGreater(len(rep_cells), 0)
        self.assertTrue(all(not c.executable for c in rep_cells))

        # Cannot execute without a sealed lead list.
        with self.assertRaises(ValueError):
            lgr.build_replication_queue(lead_list=None)

        hstar_id = lgr.canonical_string(lgr.HSTAR)
        v1_218_id = lgr.canonical_string(lgr.V1, sample_size=218)
        lead_h = lgr.make_lead_scope(
            lead_id="cell:H*:screened:moderate",
            kind="cell",
            cell=hstar_id,
            generator="screened",
            regime="moderate",
        )
        lead_b = lgr.make_lead_scope(
            lead_id="effect:v1_b218:twohop:moderate",
            kind="effect",
            cell=v1_218_id,
            generator="twohop",
            regime="moderate",
            comparator=lgr.canonical_string(lgr.V1),
        )
        pkgh_sha, pkgj_sha, approval = "a" * 64, "b" * 64, "c" * 64

        # Missing approval or manifest digests refused.
        with self.assertRaises(ValueError):
            lgr.seal_lead_list(
                (lead_h,), pkgh_manifest_sha256=pkgh_sha, pkgj_manifest_sha256=pkgj_sha, approval_digest=""
            )
        with self.assertRaises(ValueError):
            lgr.seal_lead_list(
                (lead_h,), pkgh_manifest_sha256="bad", pkgj_manifest_sha256=pkgj_sha, approval_digest=approval
            )

        # Empty lead list IS valid (A4 rev 3 sec 4.8.5) and yields zero dispatched cells.
        empty_sealed = lgr.seal_lead_list(
            (), pkgh_manifest_sha256=pkgh_sha, pkgj_manifest_sha256=pkgj_sha, approval_digest=approval
        )
        self.assertEqual(lgr.build_replication_queue(lead_list=empty_sealed), ())
        self.assertEqual(empty_sealed.support_fit_keys(), frozenset())

        sealed = lgr.seal_lead_list(
            (lead_h, lead_b),
            pkgh_manifest_sha256=pkgh_sha,
            pkgj_manifest_sha256=pkgj_sha,
            approval_digest=approval,
        )
        # Tampered digest or mismatched approval / manifest digests refused.
        tampered = lgr.SealedLeadList(
            leads=sealed.leads,
            pkgh_manifest_sha256=sealed.pkgh_manifest_sha256,
            pkgj_manifest_sha256=sealed.pkgj_manifest_sha256,
            approval_digest=sealed.approval_digest,
            lead_list_sha256="0" * 64,
        )
        with self.assertRaises(ValueError):
            lgr.build_replication_queue(lead_list=tampered)
        with self.assertRaises(ValueError):
            lgr.verify_sealed_lead_list(sealed, expected_approval_digest="f" * 64)
        with self.assertRaises(ValueError):
            lgr.verify_sealed_lead_list(sealed, expected_pkgh_sha256="f" * 64)

        # Substituting any discovery seed (11-20) into replication seeds is refused.
        with self.assertRaises(ValueError):
            lgr.build_replication_queue(lead_list=sealed, seeds=(11, *range(22, 31)))

        # Unknown lead cell is refused.
        with self.assertRaises(ValueError):
            lgr.make_lead_scope(
                lead_id="bad", kind="cell", cell="X.nonexistent", generator="screened", regime="moderate"
            )

        # Valid sealed lead list builds scoped replication queue & fit-key support.
        queue = lgr.build_replication_queue(lead_list=sealed)
        self.assertEqual(len(queue), 2)
        self.assertEqual({c.canonical_str for _, c in queue}, {hstar_id, v1_218_id})
        self.assertTrue(all(c.tier == "A4-Rep" and c.executable for _, c in queue))
        # Cell lead covers all applicable generators (A4 4.8.7); effect lead covers only its named generator.
        self.assertEqual({k.generator for k in lead_h.fit_keys}, set(lgr.A3_GENERATORS))
        self.assertEqual({k.generator for k in lead_b.fit_keys}, {"twohop"})

        # Hand-built LeadScope with forged fit_keys is rejected by seal_lead_list and verify_sealed_lead_list.
        forged_lead = lgr.LeadScope(
            lead_id="forged",
            kind="effect",
            cell=v1_218_id,
            generator="twohop",
            regime="moderate",
            fit_keys=(*lead_b.fit_keys, *lead_h.fit_keys),
            comparator=lgr.canonical_string(lgr.V1),
        )
        with self.assertRaises(ValueError):
            lgr.seal_lead_list(
                (forged_lead,),
                pkgh_manifest_sha256=pkgh_sha,
                pkgj_manifest_sha256=pkgj_sha,
                approval_digest=approval,
            )
        forged_sealed = lgr.SealedLeadList(
            leads=(forged_lead,),
            pkgh_manifest_sha256=pkgh_sha,
            pkgj_manifest_sha256=pkgj_sha,
            approval_digest=approval,
            lead_list_sha256=lgr._lead_list_digest((forged_lead,), pkgh_sha, pkgj_sha, approval),
        )
        with self.assertRaises(ValueError):
            lgr.verify_sealed_lead_list(forged_sealed)

        # registry_sha256 changes when effects_sha changes.
        self.assertNotEqual(
            lgr.registry_sha256(effects_sha="1" * 64),
            lgr.registry_sha256(effects_sha="2" * 64),
        )


if __name__ == "__main__":
    unittest.main()
