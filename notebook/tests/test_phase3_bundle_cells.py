"""The notebook's Phase 3 cells import their definitions and read a stored build when ``ABACUS_PHASE3_BUNDLE`` is set.

Three things are pinned. The definitions that moved to ``abacus_core.asof_history`` and
``abacus_core.arm1_graph`` are imported, not defined, by the notebook. With the switch unset the inline
builders run; with it set the loaded build is used and the inline builders are never reached. A store that
cannot be loaded raises ``Phase3BundleError`` and nothing falls back to computing.
"""

import ast
import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core import arm1_graph, asof_history
from abacus_core.phase3_build import MANIFEST, Phase3BundleError

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
HORIZONS = (1, 3, 6, 12)
SWITCH = "ABACUS_PHASE3_BUNDLE"
MARKER = re.compile(r"^# t3\d\d-[a-z0-9-]+$")
MODULES = (asof_history, arm1_graph)


def cell_source(cell_id):
    cells = {cell.get("id"): cell for cell in json.loads(NOTEBOOK.read_text())["cells"]}
    return "".join(cells[cell_id]["source"])


def all_code():
    return {c.get("id"): "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
            if c["cell_type"] == "code"}


def segment(cell_id, marker):
    """The lines of one cell from its ``marker`` comment up to the next marker comment."""
    lines = cell_source(cell_id).splitlines()
    start = lines.index(marker)
    end = next((i for i in range(start + 1, len(lines)) if MARKER.match(lines[i])), len(lines))
    return "\n".join(lines[start:end]) + "\n"


def run(source, namespace):
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(compile(source, "cell", "exec"), namespace)
    return printed.getvalue()


def moved_names():
    names = set()
    for module in MODULES:
        for node in ast.parse(Path(str(module.__file__)).read_text()).body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                names.add(node.targets[0].id)
    return names


def refuse(name):
    def raiser(*_args, **_kwargs):
        raise AssertionError(f"{name} ran although the build was loaded")
    return raiser


class StaticTests(unittest.TestCase):
    def test_no_cell_defines_a_moved_name(self):
        moved = moved_names()
        for cell_id, source in all_code().items():
            defined = set()
            for node in ast.parse(source).body:
                if isinstance(node, ast.FunctionDef | ast.ClassDef):
                    defined.add(node.name)
                elif isinstance(node, ast.Assign):
                    defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
            with self.subTest(cell=cell_id):
                self.assertEqual(defined & moved, set())

    def test_the_moved_names_are_imported_by_name_from_their_modules(self):
        moved = {m.__name__.rsplit(".", 1)[1]: {n for n in vars(m) if n in moved_names()} for m in MODULES}
        imported = {}
        for source in all_code().values():
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and node.module in {f"abacus_core.{m}" for m in moved}:
                    self.assertNotIn("*", [a.name for a in node.names])
                    imported.setdefault(node.module, set()).update(a.name for a in node.names)
        for name in ("monthly_history_asof", "apply_arm1", "load_frozen_config"):
            self.assertIn(name, imported["abacus_core.asof_history"])
        for name in ("run_granger_family", "raw_arm1_edgeset", "final_arm1_graph", "edges_digest", "build_edge_cache"):
            self.assertIn(name, imported["abacus_core.arm1_graph"])
        for module, names in imported.items():
            self.assertLessEqual(names, moved[module.rsplit(".", 1)[1]], module)

    def test_the_switch_is_read_once_and_the_loader_called_once_outside_any_handler(self):
        sources = all_code()
        named = [k for k, s in sources.items() for n in ast.walk(ast.parse(s))
                 if isinstance(n, ast.Constant) and n.value == SWITCH]
        self.assertEqual(named, ["t311-exec"])
        calls = [n for s in sources.values() for n in ast.walk(ast.parse(s))
                 if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "load_phase3"]
        self.assertEqual(len(calls), 1)
        for source in sources.values():
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Try):
                    text = ast.unparse(node)
                    self.assertNotIn("load_phase3", text)
                    self.assertNotIn("Phase3BundleError", text)

    def test_exactly_one_conditional_expression_chooses_the_build(self):
        tests = [ast.unparse(n.test) for s in all_code().values() for n in ast.walk(ast.parse(s))
                 if isinstance(n, ast.IfExp) and "t311_bundle" in ast.unparse(n.test)]
        self.assertEqual(tests, ["t311_bundle is not None"])

    def test_fold_audit_and_loaded_helpers_are_imported_from_phase3_build_not_defined_in_notebook(self):
        forbidden = {"t312_fold_audit", "t312_fold_loaded", "audit_phase3_fold", "load_phase3_fold"}
        imported = set()
        for cell_id, source in all_code().items():
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    with self.subTest(cell=cell_id, name=node.name):
                        self.assertNotIn(node.name, forbidden)
                if isinstance(node, ast.ImportFrom) and node.module == "abacus_core.phase3_build":
                    names = [alias.name for alias in node.names]
                    self.assertNotIn("*", names)
                    imported.update(names)
        self.assertTrue({"audit_phase3_fold", "load_phase3_fold"} <= imported, imported)
        defs_calls = {
            getattr(n.func, "attr", getattr(n.func, "id", None))
            for n in ast.walk(ast.parse(cell_source("t312-defs"))) if isinstance(n, ast.Call)
        }
        self.assertIn("audit_phase3_fold", defs_calls)
        asof_names = {
            n.id for n in ast.walk(ast.parse(segment("t312-exec", "# t312-asof"))) if isinstance(n, ast.Name)
        }
        self.assertIn("load_phase3_fold", asof_names)


def frozen_nodes():
    frozen = asof_history.load_frozen_config(ROOT / "config/frozen_series_config_v1.json")
    return [frozen["node_set"]["target"], *frozen["node_set"]["predictors"]]


FOLD_ASOF = [pd.Timestamp(f"{y}-{m:02d}-01") + pd.offsets.MonthEnd(0) for y in range(2000, 2026) for m in (1, 4, 7, 10)]


def fake_build(nodes=None, **extra):
    nodes = nodes or frozen_nodes()
    index = pd.period_range("1999-01", "2025-12", freq="M")
    z = pd.DataFrame(np.nan, index=index, columns=nodes)
    return SimpleNamespace(
        asof=dict(enumerate(FOLD_ASOF)), z={i: z for i in range(104)}, proxy={i: ("A", "B") for i in range(104)},
        edges_digest="e" * 8, tables_digest="t" * 8, fixedb_digest="f" * 8, **extra,
    )


class FirstExecCellTests(unittest.TestCase):
    """3.1.1-2: where the switch is read, and what each side of it calls."""

    def run_cell(self, environment, history):
        patches = [
            mock.patch.object(asof_history, "load_events_by_series", lambda *a, **k: {}),
            mock.patch.object(asof_history, "monthly_history_asof", history),
            mock.patch.dict(os.environ, {**{k: v for k, v in os.environ.items() if k != SWITCH}, **environment}, clear=True),
        ]
        namespace = {"__name__": "cell"}
        with contextlib.ExitStack() as stack, contextlib.chdir(ROOT):
            for patch in patches:
                stack.enter_context(patch)
            for cell_id in ("t130-defs", "t311-defs"):
                run(cell_source(cell_id), namespace)
            printed = run(cell_source("t311-exec"), namespace)
        return namespace, printed

    def test_unset_the_inline_builder_runs_once_per_fold_and_once_more_for_the_panel(self):
        calls = []

        def history(events, asof, policies, first_vintages, fallback=True):
            calls.append(asof)
            wide = pd.DataFrame(1.0, index=pd.period_range("1999-01", "2025-12", freq="M"), columns=list(policies))
            return wide, pd.DataFrame({"series": [], "vintage_proxy": []})

        with mock.patch("abacus_core.phase3_build.load_phase3", refuse("load_phase3")):
            namespace, printed = self.run_cell({}, history)
        self.assertIsNone(namespace["PHASE3_BUILD"])
        self.assertEqual(len(calls), 105)
        self.assertNotIn("phase3_bundle", printed)

    def test_set_the_store_is_read_and_no_history_is_built(self):
        with tempfile.TemporaryDirectory() as store:
            Path(store, MANIFEST).write_text(json.dumps({"content_digest": "c" * 8}))
            build = fake_build()
            with mock.patch("abacus_core.phase3_build.load_phase3", return_value=build) as loader:
                namespace, printed = self.run_cell({SWITCH: store}, refuse("monthly_history_asof"))
        loader.assert_called_once()
        self.assertEqual(loader.call_args.args[0], store)
        self.assertEqual(loader.call_args.args[1], ROOT)
        self.assertIs(namespace["PHASE3_BUILD"], build)
        for line in ("phase3_bundle_content_digest cccccccc", "phase3_bundle_edges_digest eeeeeeee",
                     "phase3_bundle_tables_digest tttttttt", "phase3_bundle_fixedb_digest ffffffff"):
            self.assertIn(line, printed)
        self.assertEqual(len(namespace["records"]), 416)

    def test_a_store_that_cannot_be_loaded_raises_and_nothing_is_computed(self):
        with tempfile.TemporaryDirectory() as store:      # an empty directory: no manifest
            with self.assertRaises(Phase3BundleError):
                self.run_cell({SWITCH: store}, refuse("monthly_history_asof"))

    def test_a_loader_failure_propagates(self):
        with mock.patch("abacus_core.phase3_build.load_phase3", side_effect=Phase3BundleError("stale")):
            with self.assertRaisesRegex(Phase3BundleError, "stale"):
                self.run_cell({SWITCH: "/store"}, refuse("monthly_history_asof"))


def granger_table(h, tested=860):
    status = ["tested"] * tested + ["overlap"] * (870 - tested)
    return pd.DataFrame({
        "status": status, "reference": arm1_graph.primary_reference(h), "df_resid": 80.0,
        "stat": 1.0, "stat_ols": 1.0, "stat_primary": 1.0, "p_raw": 0.5, "p_F": 0.5, "p_ols": 0.5,
    }, index=range(870))


def identity_map(function, items, _workers):
    return [function(item) for item in items]


class FamilySegmentTests(unittest.TestCase):
    def namespace(self, build, **overrides):
        keys = [(f, h) for f in range(104) for h in HORIZONS]
        namespace = {
            "PHASE3_BUILD": build, "np": np, "pd": pd, "HORIZONS": HORIZONS, "FOLD_ASOF": FOLD_ASOF,
            "MIN_DF_RESID": 30, "primary_reference": arm1_graph.primary_reference,
            "FIXEDB_REF": {(3, 3): 1, (104, 5): 2}, "FIXEDB_PINNED_QUANTILES": {(3, 3): 1}, "GRAPH_WORKERS": 1,
            "t312_clock": 0.0, "t312_cpi_compared": dict.fromkeys(keys, 0),
            "fixedb_reference": refuse("fixedb_reference"), "assert_fixedb_pins": lambda refs: None,
            "graph_wall": lambda stage, clock: clock,
        }
        namespace.update(overrides)
        return namespace

    def test_loaded_the_tables_and_references_come_from_the_build_and_no_family_is_computed(self):
        tables = {(f, h): granger_table(h) for f in range(104) for h in HORIZONS}
        refs = {(3, 3): 1, (109, 5): np.zeros(3)}
        build = SimpleNamespace(tables=tables, fixedb=refs)
        namespace = self.namespace(
            build, parallel_map=refuse("parallel_map"), build_fixedb_refs=refuse("build_fixedb_refs"),
            t312_family=refuse("t312_family"), t312_family_keys=refuse("t312_family_keys"),
        )
        printed = run(segment("t312-exec", "# t312-real-families"), namespace)
        self.assertIs(namespace["GRANGER_RESULTS"][(0, 1)], tables[(0, 1)])
        self.assertEqual(len(namespace["GRANGER_RESULTS"]), 416)
        self.assertEqual(set(namespace["FIXEDB_REF"]), set(refs) | {(104, 5)})   # the demo's key stays, as inline
        self.assertIn("t312_real_ok", printed)

    def test_loaded_with_only_the_reference_keys_stored_they_are_regenerated(self):
        tables = {(f, h): granger_table(h) for f in range(104) for h in HORIZONS}
        regenerated = {(3, 3): 1, (7, 7): np.ones(2)}
        build = SimpleNamespace(tables=tables, fixedb={}, regenerate_fixedb=mock.Mock(return_value=regenerated))
        namespace = self.namespace(build, parallel_map=refuse("parallel_map"), build_fixedb_refs=refuse("b"))
        run(segment("t312-exec", "# t312-real-families"), namespace)
        build.regenerate_fixedb.assert_called_once_with(1)
        self.assertEqual(set(namespace["FIXEDB_REF"]), set(regenerated) | {(104, 5)})

    def test_unset_the_families_and_references_are_computed(self):
        built = mock.Mock(return_value={(3, 3): 1, (1, 1): np.zeros(1)})
        namespace = self.namespace(
            None, parallel_map=identity_map, build_fixedb_refs=built, t312_family_keys=lambda key: set(),
            t312_family=lambda key: granger_table(key[1]),
        )
        run(segment("t312-exec", "# t312-real-families"), namespace)
        built.assert_called_once()
        self.assertEqual(len(namespace["GRANGER_RESULTS"]), 416)

    def test_a_loaded_table_the_audit_rejects_stops_the_run(self):
        tables = {(f, h): granger_table(h) for f in range(104) for h in HORIZONS}
        tables[(3, 6)] = granger_table(6, tested=859)         # 11 overlap rows: the 870 / 10 shape is audited
        namespace = self.namespace(SimpleNamespace(tables=tables, fixedb={(3, 3): 1}))
        with self.assertRaises(AssertionError):
            run(segment("t312-exec", "# t312-real-families"), namespace)


FIRST_DISCLOSED = {
    "cpi_level_events": None, "pd": pd,
    "first_disclosed": lambda events: pd.DataFrame({"series": ["CPIAUCNS"], "period_end": [pd.Timestamp("2000-01-31")], "value": [1.0]}),
}


class AsofSegmentTests(unittest.TestCase):
    def test_loaded_folds_are_read_from_the_build_and_audited(self):
        build = SimpleNamespace(
            hist={i: f"hist{i}" for i in range(104)}, z={i: f"z{i}" for i in range(104)},
            d={i: f"d{i}" for i in range(104)}, proxy={i: ("X",) for i in range(104)}, asof=dict(enumerate(FOLD_ASOF)),
        )
        audits = []
        target_frames = {h: f"targets{h}" for h in HORIZONS}
        namespace = {
            "PHASE3_BUILD": build, "HORIZONS": HORIZONS, "FOLD_ASOF": FOLD_ASOF, "GRAPH_WORKERS": 1,
            "t312_clock": 0.0, "graph_wall": lambda stage, clock: clock, "parallel_map": identity_map,
            "t312_folds": {h: [SimpleNamespace(test_start=a) for a in FOLD_ASOF] for h in HORIZONS},
            "cpi_pi_target_frames": target_frames,
            "t312_fold_inputs": refuse("t312_fold_inputs"),
            **FIRST_DISCLOSED,
        }

        def record_audit(fold_id, hist, d, *, target_frames, first_disclosed_level):
            audits.append((fold_id, hist, d, target_frames, first_disclosed_level))
            return [f"line{fold_id}"], {1: fold_id}

        run(re.sub(r"^# t312-real-families.*", "", cell_source("t312-defs"), flags=re.S), namespace)
        with mock.patch("abacus_core.phase3_build.audit_phase3_fold", side_effect=record_audit):
            printed = run(segment("t312-exec", "# t312-asof"), namespace)
        self.assertEqual(audits[5][:4], (5, "hist5", "d5", target_frames))
        self.assertIs(audits[5][4], namespace["t312_fd_level"])
        self.assertEqual(namespace["t312_z_by_fold"][7], "z7")
        self.assertEqual(namespace["t312_d_by_fold"][7], "d7")
        self.assertEqual(namespace["t312_proxy_by_fold"][7], {"X"})
        self.assertEqual(namespace["t312_cpi_compared"][(7, 1)], 7)
        self.assertIn("line103", printed)

    def test_unset_the_inline_fold_inputs_run(self):
        item = ("z", "d", {"P"}, ["line"], {h: 1 for h in HORIZONS})
        namespace = {
            "PHASE3_BUILD": None, "HORIZONS": HORIZONS, "FOLD_ASOF": FOLD_ASOF[:2], "GRAPH_WORKERS": 1,
            "t312_clock": 0.0, "graph_wall": lambda stage, clock: clock, "parallel_map": identity_map,
            "t312_fold_inputs": lambda fold_id: item, "load_phase3_fold": refuse("load_phase3_fold"),
            **FIRST_DISCLOSED,
        }
        with mock.patch("abacus_core.phase3_build.load_phase3_fold", refuse("load_phase3_fold")):
            run(segment("t312-exec", "# t312-asof"), namespace)
        self.assertEqual(namespace["t312_proxy_by_fold"][1], {"P"})


class EdgeSegmentTests(unittest.TestCase):
    def test_loaded_raw_edges_come_from_the_build(self):
        record = {"reference": "r", "m_tested": 1, "n_bh": 1, "n_by": 0, "n_bh_F": 1}
        raw = {(f, h): (SimpleNamespace(edges=()), dict(record)) for f in range(104) for h in HORIZONS}
        namespace = {
            "PHASE3_BUILD": SimpleNamespace(raw_edges=lambda: raw), "GRANGER_RESULTS": {k: None for k in raw},
            "raw_arm1_edgeset": refuse("raw_arm1_edgeset"), "by_floor_limited": lambda m, q: False, "BH_Q": 0.05,
        }
        printed = run(segment("t313-exec", "# t313-real"), namespace)
        self.assertIs(namespace["RAW_EDGES"], raw)
        self.assertIn("t313_real_ok", printed)

    def test_unset_raw_edges_are_computed_for_every_family(self):
        record = {"reference": "r", "m_tested": 1, "n_bh": 1, "n_by": 0, "n_bh_F": 1}
        keys = [(f, h) for f in range(104) for h in HORIZONS]
        namespace = {
            "PHASE3_BUILD": None, "GRANGER_RESULTS": dict.fromkeys(keys),
            "t312_folds": {h: [None] * 104 for h in HORIZONS}, "t312_nodes": [], "t312_overlap": [],
            "raw_arm1_edgeset": lambda *a: (SimpleNamespace(edges=()), dict(record)),
            "by_floor_limited": lambda m, q: False, "BH_Q": 0.05,
        }
        run(segment("t313-exec", "# t313-real"), namespace)
        self.assertEqual(len(namespace["RAW_EDGES"]), 416)

    def final_namespace(self, build, **overrides):
        keys = [(f, h) for f in range(104) for h in HORIZONS]
        record = {"node_set": ("A",)}
        final = {k: (SimpleNamespace(), dict(record)) for k in keys}
        namespace = {
            "PHASE3_BUILD": build, "RAW_EDGES": {k: (SimpleNamespace(fold=None, excluded_pairs=()), dict(record)) for k in keys},
            "GRANGER_RESULTS": dict.fromkeys(keys), "t312_proxy_by_fold": {f: set() for f in range(104)},
            "t312_z_by_fold": {f: None for f in range(104)},
            "fold_diagnostics": lambda results, es, rec, prev, nodes, proxy: {"fold_id": 0, "jaccard": float("nan")},
            "diagnostics_table": lambda rows: pd.DataFrame({"fold_id": [0] * len(rows), "jaccard": [float("nan")] * len(rows)}),
            "expectation_findings": lambda table: pd.DataFrame({"a": [1]}), "pd": pd,
        }
        namespace.update(overrides)
        return namespace, final

    def test_loaded_final_edges_come_from_the_build(self):
        namespace, final = self.final_namespace(None)
        namespace["PHASE3_BUILD"] = SimpleNamespace(final_edges=lambda: final)
        namespace["final_arm1_graph"] = refuse("final_arm1_graph")
        printed = run(segment("t342-exec", "# t342-real"), namespace)
        self.assertIs(namespace["FINAL_EDGES"], final)
        self.assertIn("t342_real_ok", printed)

    def test_unset_final_edges_are_computed(self):
        namespace, final = self.final_namespace(None)
        calls = []
        namespace["final_arm1_graph"] = lambda *a: calls.append(a) or final[(0, 1)]
        run(segment("t342-exec", "# t342-real"), namespace)
        self.assertEqual(len(calls), 416)


class DeterminismAndCacheTests(unittest.TestCase):
    def test_loaded_the_second_build_is_skipped_and_says_why(self):
        namespace = {
            "PHASE3_BUILD": SimpleNamespace(), "FINAL_EDGES": {"k": 1}, "edges_digest": lambda edges: "d",
            "pass2_plan": refuse("pass2_plan"), "t341_second_build": refuse("t341_second_build"),
            "t341_assert_same_build": refuse("t341_assert_same_build"), "t341_serial_control": refuse("t341_serial_control"),
            "graph_wall": refuse("graph_wall"), "t341_clock": 0.0, "GRANGER_RESULTS": {}, "FOLD_ASOF": FOLD_ASOF,
            "GRAPH_WORKERS": 1,
        }
        printed = run(segment("t341-exec", "# t341-determinism"), namespace)
        self.assertIn("t341_determinism_skipped", printed)
        self.assertIn("phase3_build check", printed)
        self.assertIs(namespace["t341_second"], namespace["FINAL_EDGES"])

    def test_unset_the_second_build_runs_and_is_compared(self):
        calls = []
        namespace = {
            "PHASE3_BUILD": None, "FINAL_EDGES": {"k": 1}, "edges_digest": lambda edges: "d", "GRANGER_RESULTS": {},
            "pass2_plan": lambda n, w: ([2, 1, 0], 2), "FOLD_ASOF": FOLD_ASOF[:3], "GRAPH_WORKERS": 1,
            "t341_second_build": lambda ids, workers: calls.append("second") or ({"k": 1}, {}),
            "t341_assert_same_build": lambda *a: calls.append("same"),
            "t341_serial_control": lambda *a: calls.append("serial"),
            "graph_wall": lambda stage, clock: clock, "t341_clock": 0.0,
        }
        run(segment("t341-exec", "# t341-determinism"), namespace)
        self.assertEqual(calls, ["second", "same", "serial"])

    def test_loaded_the_cache_comes_from_the_build(self):
        cache = {(f, h): {} for f in range(104) for h in HORIZONS}
        namespace = {
            "PHASE3_BUILD": SimpleNamespace(edge_cache=lambda: cache), "build_edge_cache": refuse("build_edge_cache"),
            "edge_cache_coverage": lambda c: pd.DataFrame({"N": [30] * 416, "arm": ["arm1"] * 416, "h": [h for _f, h in c]}),
            "edge_cache_get": lambda c, f, h: c[(f, h)], "FOLD_ASOF": FOLD_ASOF, "HORIZONS": HORIZONS,
            "pd": pd,
        }
        printed = run(segment("t341-exec", "# t341-cache"), namespace)
        self.assertIs(namespace["EDGE_CACHE"], cache)
        self.assertIn("t341_cache_ok", printed)

    def test_unset_the_cache_is_built_from_the_final_edges(self):
        cache = {(f, h): {} for f in range(104) for h in HORIZONS}
        namespace = {
            "PHASE3_BUILD": None, "build_edge_cache": lambda *a: cache, "FINAL_EDGES": {}, "GRANGER_RESULTS": {},
            "t312_folds": {}, "t312_overlap": [], "t312_nodes": [],
            "edge_cache_coverage": lambda c: pd.DataFrame({"N": [30] * 416, "arm": ["arm1"] * 416, "h": [h for _f, h in c]}),
            "edge_cache_get": lambda c, f, h: c[(f, h)], "FOLD_ASOF": FOLD_ASOF, "HORIZONS": HORIZONS, "pd": pd,
        }
        run(segment("t341-exec", "# t341-cache"), namespace)
        self.assertIs(namespace["EDGE_CACHE"], cache)


if __name__ == "__main__":
    unittest.main()
