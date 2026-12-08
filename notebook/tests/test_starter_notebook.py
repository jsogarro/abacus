"""The notebook only reads and previews the materialized feature CSV."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from abacus_core.benchmarks.tuning import TRACE_COLUMNS
from abacus_core.timing import (
    TimingPolicy,
    build_monthly_folds,
    scoreable_validation_origins,
)

ROOT = Path(__file__).resolve().parents[2]


def _empty_dict() -> dict:
    return {}
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"

# Notebook loading must never import the materializer or replay source history.
# Pure contract helpers (timing, temporal, experiment_contracts) may be imported
# for the fold audit; acquisition, caching, derivation and materialization
# modules may not. The Phase 4 model subpackage and the Phase 5 benchmarks
# subpackage are each listed module by module: both fit on tensors or frames
# the notebook already holds and read no file, so neither can acquire, cache,
# derive or materialize anything. `tuning.oos` reads only
# the freeze and expectation files the caller names and writes nothing (D-087).
# A new module is added here by name, never by prefix.
READ_ONLY_CORE = (
    "abacus_core", "abacus_core.timing", "abacus_core.temporal", "abacus_core.experiment_contracts",
    "abacus_core.model", "abacus_core.model.ar_skip", "abacus_core.model.aux_labels", "abacus_core.model.dataset",
    "abacus_core.model.decomposition", "abacus_core.model.decoder", "abacus_core.model.device",
    "abacus_core.model.edges", "abacus_core.model.fold_fit", "abacus_core.model.graph_parallel",
    "abacus_core.model.invariants",
    "abacus_core.model.loss", "abacus_core.model.rgat", "abacus_core.model.run_specs",
    "abacus_core.model.tcn", "abacus_core.model.tensors", "abacus_core.model.training",
    "abacus_core.model.walkforward", "abacus_core.model.wild_bootstrap",
    "abacus_core.model.artefacts", "abacus_core.run_manifest",
    "abacus_core.seeding",
    "abacus_core.benchmarks.features", "abacus_core.benchmarks.sarima_baseline",
    "abacus_core.benchmarks.xgboost_baseline", "abacus_core.benchmarks.harness",
    "abacus_core.benchmarks.bridge_baseline", "abacus_core.benchmarks.tuning",
    "abacus_core.evaluation",
    # Task 6b.2.1's inference battery: pure statistics over frames it is handed.
    # It reads no file, writes nothing and cannot materialize; its own imports
    # (evaluation, and lazily tuning.benchmarks for the canonical benchmark ids)
    # are relative imports inside abacus_core, which this guard already bypasses.
    "abacus_core.inference",
    # Task 6b.2.5's reporting layer over inference and evaluation (D-102): it
    # filters frames it is handed and labels the result. Reads no file.
    "abacus_core.reporting.stratified",
    "abacus_core.tuning.oos",
    # The full power-screen test path reads explicitly named authority files
    # through expected_context/load_frozen, then requires a verified freeze and
    # test-graph access. These modules do no I/O on import; no CLI is invoked.
    "abacus_core.tuning.cli", "abacus_core.tuning.freeze",
    "abacus_core.tuning.v2_registry",
    "abacus_core.tuning.v2_launch",
    # Task 6a.EXE-PREGATE2's bundle cell: the bundle writer and loader, the graph
    # builder that produces all three floors, the provider's input record and the
    # floor registry. None reads a file it was not handed, and none can materialize.
    "abacus_core.tuning.benchmarks",   # the 5.1.1 cell calls sarima_adapter, the C.5 policy
    "abacus_core.tuning.bundle", "abacus_core.tuning.graph", "abacus_core.tuning.protocol",
    "abacus_core.tuning.providers", "abacus_core.tuning.registry",
    # G2-2 ref 43: freeze-CLI input writers. They write JSON the caller names and
    # freeze nothing; they cannot materialize.
    "abacus_core.tuning.freeze_build",
    # Tasks 6a.2.3/6b.2.4's Arm 4/5 control path: the rewire, the Arm 5 empty
    # graph, the preflight and the digest reader/writer, the one handoff resolver
    # (a pure path resolver with no default and no I/O) and the read-only
    # attribution over panels the caller has already read. `tuning` itself is
    # listed because the notebook imports the `controls` submodule from it.
    "abacus_core.tuning", "abacus_core.tuning.controls", "abacus_core.tuning.handoff",
    # Step 1 / DU-015 power screen: the screen, the gate and the bootstrap. Off
    # unless ABACUS_SCREEN=power; importing the module does no I/O.
    "abacus_core.tuning.power_screen",
    # DU-021's registries and launchers do no I/O on import. Launchers write
    # artifacts only when explicitly called, like tuning.v2_launch above.
    "abacus_core.tuning.power_registry", "abacus_core.tuning.power_launch",
    "abacus_core.attribution",
    # Phase 3 as a one-time build (D-120): the as-of histories and Arm 1 graph the notebook used to
    # define inline, and the reader of their stored build. The reader opens only the store and the
    # frozen inputs it was handed, and writes nothing.
    "abacus_core.asof_history", "abacus_core.arm1_graph", "abacus_core.phase3_build",
    # A recorded run's benchmark panels, read back through read_panel and audited; the reader writes nothing.
    "abacus_core.recorded_benchmarks",
)
CORE_SOURCE = ROOT / "src"


def is_core_module(name):
    """Whether a dotted name is an abacus_core module or package on disk."""
    path = CORE_SOURCE.joinpath(*name.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def forbidden_core_imports(source):
    """Every abacus_core module a piece of code imports that is not on the list.

    Names are exact. `import abacus_core.x` imports the module abacus_core.x,
    and `from abacus_core.pkg import x` imports abacus_core.pkg.x as well when
    x is itself a module, so each has to be on the list in its own right; an
    allowed parent package does not admit its submodules.
    """
    import ast

    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module)
            imported.update(
                f"{node.module}.{alias.name}" for alias in node.names
                if is_core_module(f"{node.module}.{alias.name}")
            )
    core = {name for name in imported if name == "abacus_core" or name.startswith("abacus_core.")}
    return sorted(core - set(READ_ONLY_CORE))


# The static check reads only the notebook's own cells. The run-time guard is
# installed for the whole tests/heavy run, so it also sees the imports a listed
# module makes for itself; test_every_listed_module_loads_under_the_guard checks
# that here. Relative imports inside abacus_core bypass it.
IMPORT_GUARD = r'''
import builtins
import os
READ_ONLY_CORE_MODULES = set(%r)
''' % (READ_ONLY_CORE,) + r'''
original_import = builtins.__import__
def is_module(name):
    # Looked up on disk under the parent package, which is already allowed.
    # importlib.util.find_spec would import through this same hook and recurse.
    parent_name, _, leaf = name.rpartition(".")
    parent = original_import(parent_name, None, None, ("__name__",), 0)
    return any(
        os.path.isfile(os.path.join(folder, leaf + ".py"))
        or os.path.isfile(os.path.join(folder, leaf, "__init__.py"))
        for folder in getattr(parent, "__path__", ())
    )
def read_only_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and (name == "abacus_core" or name.startswith("abacus_core.")):
        # `from abacus_core import derived` arrives here as abacus_core with a
        # fromlist; the submodule is then loaded without another call, so it
        # has to be checked now.
        wanted = [name] + [name + "." + item for item in (fromlist or ())
                           if name in READ_ONLY_CORE_MODULES and is_module(name + "." + item)]
        if any(module not in READ_ONLY_CORE_MODULES for module in wanted):
            raise AssertionError("The notebook must only read its materialized CSV")
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = read_only_import
'''

# The whole notebook is executed end to end by tests/heavy, not here. Since the
# Phase 3 cells landed one execution takes tens of minutes, and nothing this
# file asserts depends on them. Here every cell up to the last one that
# resolves the project from Path.cwd() is executed; a later cell works from
# names those cells bind, so its behaviour does not depend on how the notebook
# was started.
RUN_PREFIX_AS_SCRIPT = IMPORT_GUARD + r'''
import json
import sys
from pathlib import Path

cells = json.loads(Path(sys.argv[1]).read_text())["cells"]
code_sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
cwd_cells = [index for index, source in enumerate(code_sources) if "Path.cwd()" in source]
assert cwd_cells, "expected at least one cell to resolve the project from Path.cwd()"
# With __file__ defined, as when the export runs as a script, a cell finds the
# project from the script's location instead of the working directory.
namespace = {"__name__": "__main__", "__file__": sys.argv[2]}
for source in code_sources[:cwd_cells[-1] + 1]:
    exec(compile(source, sys.argv[2], "exec"), namespace)
'''


class StarterNotebookTest(unittest.TestCase):
    def test_python_export_matches(self):
        import nbformat
        from nbconvert import PythonExporter

        script = NOTEBOOK.with_suffix(".py")
        exported, _ = PythonExporter().from_notebook_node(
            nbformat.read(NOTEBOOK, as_version=4)
        )
        self.assertEqual(script.read_bytes(), exported.encode("utf-8"))

    def test_every_nonempty_code_cell_ends_with_newline(self):
        # nbconvert's IPython filter appends a trailing newline when IPython is
        # importable and leaves the cell untouched when it is not (the CSV gate's
        # isolated venv), so a missing newline breaks notebook/export parity there.
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        missing = [
            cell.get("id")
            for cell in cells
            if cell["cell_type"] == "code"
            and (source := "".join(cell["source"]))
            and not source.endswith("\n")
        ]
        self.assertEqual(missing, [])

    def test_python_export_matches_without_ipython(self):
        import warnings
        from unittest import mock

        import nbformat
        from nbconvert import PythonExporter

        script = NOTEBOOK.with_suffix(".py")
        node = nbformat.read(NOTEBOOK, as_version=4)
        blocked = {
            "IPython": None,
            "IPython.core": None,
            "IPython.core.inputtransformer2": None,
        }
        with mock.patch.dict(sys.modules, blocked), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            exported, _ = PythonExporter().from_notebook_node(node)
        self.assertTrue(
            any("IPython is needed" in str(warning.message) for warning in caught),
            "expected nbconvert to fall back to the IPython-absent export path",
        )
        self.assertEqual(script.read_bytes(), exported.encode("utf-8"))

    def test_loading_cells_run_as_script_outside_checkout(self):
        script = NOTEBOOK.with_suffix(".py")
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", RUN_PREFIX_AS_SCRIPT, str(NOTEBOOK), str(script)],
                cwd=directory,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Rows: 432", result.stdout)
        self.assertIn("Columns: 464", result.stdout)
        self.assertIn("Source level channels: 33", result.stdout)
        self.assertIn("master_features_source-preview-v5-monthly-native-level-v1.csv", result.stdout)

    def test_the_prefix_run_stops_at_the_t311_cell(self):
        """`Path.cwd()` moves the stop point of RUN_PREFIX_AS_SCRIPT, so it must stay early.

        That script executes every code cell up to and including the LAST cell whose
        source contains ``Path.cwd()``.  When the PREGATE2 cell added one at the end of
        the notebook, this test silently began running 56 of 65 cells -- model training,
        the Granger builds and the 6a cells -- and the required suite went from minutes
        to hours.  The cell uses ``PROJECT_ROOT``, which cell 0 already sets.

        The number 25 is deliberate: it is what keeps the fast suite fast, and a change
        that moves it should fail here rather than cost four hours of CI.
        """
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
        cwd_cells = [index for index, source in enumerate(sources) if "Path.cwd()" in source]

        self.assertTrue(cwd_cells, "expected at least one cell to resolve the project from Path.cwd()")
        self.assertIn(
            "3.1.1-2 demos, then the 104 as-of dates",
            sources[cwd_cells[-1]],
            "the last Path.cwd() cell must be the t311 cell; a later one makes the fast "
            "suite run the rest of the notebook",
        )
        self.assertEqual(len(sources[: cwd_cells[-1] + 1]), 25)

    def test_the_static_check_names_exact_modules(self):
        """A submodule of an allowed package is not allowed because its parent is."""
        cases = {
            "import abacus_core.materialize": ["abacus_core.materialize"],
            "import abacus_core.model.future_module": ["abacus_core.model.future_module"],
            "import abacus_core.tuning.future_module": ["abacus_core.tuning.future_module"],
            "import abacus_core.tuning.power_launch": [],
            "from abacus_core.tuning.power_registry import build_v11_registry": [],
            "from abacus_core.tuning import power_launch, power_registry": [],
            "from abacus_core.tuning.cli import expected_context": [],
            "from abacus_core.tuning.freeze import load_frozen, require_frozen, require_test_graph_access": [],
            "from abacus_core.tuning import cli, freeze": [],
            "from abacus_core import derived": ["abacus_core.derived"],
            "from abacus_core import timing, materialize": ["abacus_core.materialize"],
            "from abacus_core.model import edges, tensors": [],
            "from abacus_core import timing": [],
            "from abacus_core.timing import TimingPolicy, build_monthly_folds": [],
            "from abacus_core.model.edges import EdgeKey, build_edge_index": [],
            "import abacus_core.model.tcn": [],
            "import pandas as pd": [],
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(forbidden_core_imports(source), expected)

    def test_the_run_time_guard_checks_what_a_from_import_pulls_in(self):
        """`from abacus_core import derived` names only abacus_core; the submodule still loads."""
        def run(statement):
            return subprocess.run(
                [sys.executable, "-I", "-B", "-c", IMPORT_GUARD + statement],
                capture_output=True, text=True,
            )
        for statement in ("from abacus_core import derived",
                          "import abacus_core.materialize",
                          "import abacus_core.tuning.future_module",
                          "from abacus_core import timing, materialize"):
            with self.subTest(statement=statement):
                result = run(statement)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("must only read its materialized CSV", result.stderr)
        for statement in ("from abacus_core import timing",
                          "import abacus_core.tuning.power_launch",
                          "from abacus_core.tuning.power_registry import build_v11_registry",
                          "from abacus_core.tuning import power_launch, power_registry",
                          "from abacus_core.tuning.cli import expected_context",
                          "from abacus_core.tuning.freeze import load_frozen, require_frozen, require_test_graph_access",
                          "from abacus_core.tuning import cli, freeze",
                          "from abacus_core.timing import TimingPolicy",
                          "from abacus_core.model.edges import build_edge_index"):
            with self.subTest(statement=statement):
                result = run(statement)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_listed_module_loads_under_the_guard(self):
        # A listed module whose own abacus_core imports are not listed passes the
        # static check and fails only in the full execution in tests/heavy. Load
        # each one under the guard here.
        statement = "".join(f"import {name}\n" for name in READ_ONLY_CORE)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", IMPORT_GUARD + statement], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_cell_imports_beyond_the_read_only_core(self):
        # The import guard only sees the cells this suite executes. This reads
        # every cell instead, so a forbidden import in a later cell fails here
        # rather than waiting for the full execution in tests/heavy.
        import json

        cells = json.loads(NOTEBOOK.read_text())["cells"]
        code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
        self.assertEqual(sorted({name for source in code for name in forbidden_core_imports(source)}), [])
        core = [source for source in code if "abacus_core" in source]
        self.assertTrue(core, "expected the notebook to import the read-only core")

    def test_loader_from_project_and_notebook_directories_matches_csv(self):
        code = IMPORT_GUARD + r'''
import json
import sys
from pathlib import Path
import pandas as pd

document = json.loads(Path(sys.argv[1]).read_text())
cells = document["cells"]
code_sources = [
    "".join(cell["source"])
    for cell in cells
    if cell["cell_type"] == "code"
]
preview_sources = [source.strip() for source in code_sources]
assert "master_features_df.head()" in preview_sources
assert "master_features_df.tail()" in preview_sources
assert any("master_features_df = pd.read_csv(features_path" in source for source in code_sources)
assert any(
    "adfuller" in source
    and "kpss" in source
    and "CPIAUCNS__level__value" in source
    for source in code_sources
)
assert any(
    "plt.plot" in source
    and "CPIAUCNS__level__value" in source
    and "* 100" not in source
    for source in code_sources
)
assert any(
    "source-preview feature CSV" in "".join(cell["source"])
    and "does not materialize or revalidate" in "".join(cell["source"])
    for cell in cells
    if cell["cell_type"] == "markdown"
)
# Without __file__, as in Jupyter, a cell finds the project from Path.cwd().
# Run every cell up to the last one that consults it, from each directory. A
# later cell works from names those cells already bound, so its behaviour does
# not depend on the directory; it is executed once, by the export test.
cwd_cells = [index for index, source in enumerate(code_sources) if "Path.cwd()" in source]
assert cwd_cells, "expected at least one cell to resolve the project from Path.cwd()"
namespace = {"__name__": "__main__", "display": lambda value: None}
for source in code_sources[:cwd_cells[-1] + 1]:
    exec(compile(source, "<starter cell>", "exec"), namespace)
features = namespace["master_features_df"]
pd.testing.assert_frame_equal(features, pd.read_csv(namespace["features_path"], float_precision="round_trip"))
assert features.shape == (432, 464)
assert features.head().iloc[0]["origin"] == "1990-01-31"
assert features.tail().iloc[-1]["origin"] == "2025-12-31"
assert features["policy_id"].unique().tolist() == ["source-preview-v5-monthly-native-level-v1"]
level_value_columns = [column for column in features.columns if column.endswith("__level__value")]
level_missing_columns = [column for column in features.columns if column.endswith("__level__missing")]
assert len(level_value_columns) == 33
assert level_missing_columns == [column.replace("__level__value", "__level__missing") for column in level_value_columns]
assert "CPIAUCNS__level__value" in features.columns
assert "CPIAUCNS__level__missing" in features.columns
assert not any("__mom__" in column or "__yoy__" in column for column in features.columns)
'''
        for directory in (ROOT, ROOT / "notebook"):
            with self.subTest(directory=directory):
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", code, str(NOTEBOOK)],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


H2_CELL_ID = "6a-0-1-run"
H2_MONTHS = pd.date_range("1990-01-31", "2025-12-31", freq="ME")


def h2_folds(test_months):
    """Synthetic rolling folds on the shared 1990-2025 grid, one tuple per horizon."""
    def policy(h):
        return TimingPolicy(mode="rolling", rolling_window_years=10, validation_months=0, test_months=test_months,
                            embargo_months=max(3, h - 1), purge_months=h, rolling_status="verified")
    return {h: build_monthly_folds(H2_MONTHS, policy(h), n_folds=None, min_train_months=1) for h in (1, 3, 6, 12)}


def run_h2_cell():
    """Execute only the H2 count cell against synthetic folds and their PR-3.14 trim; no earlier cell runs."""
    import json

    cells = {cell.get("id"): cell for cell in json.loads(NOTEBOOK.read_text())["cells"]}
    source = "".join(cells[H2_CELL_ID]["source"])
    folds = h2_folds(3)
    namespace = {"t312_folds": folds, "t312_trim": {h: scoreable_validation_origins(f, h) for h, f in folds.items()},
                 "HORIZONS": (1, 3, 6, 12), "TEST_MONTHS": 3}
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(compile(source, H2_CELL_ID, "exec"), namespace)
    return namespace, printed.getvalue()


class RunMatrixCellTest(unittest.TestCase):
    def test_quarterly_folds_give_the_registered_counts(self):
        namespace, _ = run_h2_cell()
        self.assertEqual(namespace["T6A_FOLDS"], 64)
        self.assertEqual(len(namespace["t6a_matrix"]), 2_560)
        self.assertEqual(len(namespace["t6a_validation_matrix"]), 152 * 2 * 3)   # DU-007: three validation seeds
        self.assertEqual(namespace["T6A_PR_18_1_FITS"], 14_080)

    def test_validation_matrix_uses_validation_seeds(self):
        namespace, _ = run_h2_cell()
        self.assertEqual({s.seed for s in namespace["t6a_validation_matrix"]}, {0, 1, 2})
        self.assertEqual({s.seed for s in namespace["t6a_matrix"]}, {0, 1, 2, 3, 4})

    def test_test_ids_are_original_ids_and_never_validation_ids(self):
        namespace, _ = run_h2_cell()
        self.assertEqual({spec.fold_id for spec in namespace["t6a_matrix"]}, set(range(40, 104)))
        validation_ids = {spec.fold_id for spec in namespace["t6a_validation_matrix"]}
        self.assertTrue(validation_ids.isdisjoint(range(40, 104)))
        self.assertTrue(validation_ids <= set(range(40)))

    def test_validation_ids_differ_by_horizon(self):
        matrix = run_h2_cell()[0]["t6a_validation_matrix"]
        counts = {h: len({s.fold_id for s in matrix if s.horizon == h}) for h in (1, 3, 6, 12)}
        self.assertEqual(counts, {1: 39, 3: 39, 6: 38, 12: 36})
        self.assertEqual(list(matrix), sorted(matrix))


SMOKE_CELL_ID, EXE_CELL_ID = "t6a2-run", "t6a-exe-run"
STUB_MONTH_ENDS = tuple(pd.Timestamp("2000-01-31") + pd.offsets.MonthEnd(p) for p in range(30))
HELPER = "build_joint_fold_inputs_from_histories"
HEADLESS_AND_DESIGN_BUILDERS = {
    "build_fold_inputs", "build_ar_design", "build_joint_design", "build_joint_test_rows", "build_joint_fold_inputs",
}


def cell_source(cell_id):
    import json

    cells = {cell.get("id"): cell for cell in json.loads(NOTEBOOK.read_text())["cells"]}
    return "".join(cells[cell_id]["source"])


def called_names(source):
    """Every called name, bare or as an attribute (``wf.build_fold_inputs``)."""
    import ast

    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            names.add(node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", ""))
    return names


FROZEN = {"ABACUS_6A_FREEZE": "freeze.json", "ABACUS_6A_EXPECT": "expect.json"}   # the test period's authority


def run_exe_cell(environment, namespace=None):
    import os
    from unittest import mock

    from abacus_core.model.run_specs import CASES
    from abacus_core.seeding import SEEDS

    namespace = {"Path": Path, "CASES": CASES, "SEEDS": SEEDS, "t6a_matrix": (), "t6a_validation_matrix": None, **(namespace or {})}
    with mock.patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(compile(cell_source("t6a-root"), "t6a-root", "exec"), namespace)   # claims the root before the benchmarks
        exec(compile(cell_source(EXE_CELL_ID), EXE_CELL_ID, "exec"), namespace)
    return printed.getvalue()


def raise_guards(source):
    """Every ``if not <condition>: raise ...`` in a cell: what ``assert <condition>`` became."""
    import ast

    return [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.If)
            and isinstance(n.test, ast.UnaryOp) and isinstance(n.test.op, ast.Not)
            and len(n.body) == 1 and isinstance(n.body[0], ast.Raise)]


class JointExecutionCellsTest(unittest.TestCase):
    def test_both_cells_build_inputs_through_the_one_fold_and_horizon_helper(self):
        import ast

        for cell_id, pair in ((SMOKE_CELL_ID, ("t423_fold", "T423_H")), (EXE_CELL_ID, ("fold", "h"))):
            with self.subTest(cell=cell_id):
                source = cell_source(cell_id)
                tree = ast.parse(source)
                self.assertIn(HELPER, called_names(source))
                self.assertEqual(called_names(source) & HEADLESS_AND_DESIGN_BUILDERS, set())
                calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == HELPER]
                self.assertEqual(len(calls), 1)
                args = calls[0].args
                self.assertEqual(tuple(arg.id for arg in args[:2]), pair)             # one fold, one horizon
                self.assertEqual(args[3].id, "cpi_pi_target_frames")                   # the whole mapping; the helper indexes it
                self.assertEqual({kw.value.id for kw in calls[0].keywords if kw.arg == "lag_months"}, {"T425A_LAG"})
                self.assertEqual({kw.arg for kw in calls[0].keywords} & {"labels", "label_known_at", "targets"}, set())
                subscripted = {n.value.id for n in ast.walk(tree)
                               if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)}
                self.assertNotIn("cpi_pi_target_frames", subscripted)                 # no cell picks a horizon's frame itself

    def test_every_called_dependency_is_imported_in_its_own_cell(self):
        import ast

        for cell_id in (SMOKE_CELL_ID, EXE_CELL_ID):
            with self.subTest(cell=cell_id):
                tree = ast.parse(cell_source(cell_id))
                imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
                needed = called_names(cell_source(cell_id)) & {
                    HELPER, "ensemble", "fit_one", "run_matrix", "map_forked", "RunSpec",
                    "build_auxiliary_labels", "first_release_levels"}
                self.assertLessEqual(needed, imported)

    def test_oos_selection_comes_from_the_specs_and_counts_from_retained_positions(self):
        import ast

        exe, smoke = cell_source(EXE_CELL_ID), cell_source(SMOKE_CELL_ID)
        for source in (exe, smoke):
            self.assertNotIn("range(len(", source)
            self.assertNotIn(".test_origins", source)
        self.assertIn("t6a_retained", exe)
        self.assertIn("t6a_inputs.test.origin", smoke)
        needed = [n for n in ast.walk(ast.parse(exe)) if isinstance(n, ast.Assign)
                  and any(getattr(t, "id", "") == "t6a_needed" for t in n.targets)]
        self.assertEqual(len(needed), 1)                                              # frames only for the selected folds
        names = {n.id for n in ast.walk(needed[0].value) if isinstance(n, ast.Name)}
        self.assertIn("t6a_folds", names)
        self.assertNotIn("HORIZONS", names)
        self.assertLessEqual({"t6a_train_pick", "t6a_test_pick"}, {
            t.id for n in ast.walk(ast.parse(smoke)) if isinstance(n, ast.Assign)
            for tuple_ in n.targets for t in getattr(tuple_, "elts", [tuple_]) if isinstance(t, ast.Name)})
        for line in ("t423_train_batch.x[[t423_train.index(p) for p in t6a_train_pos]]",
                     "t423_test_batch.x[[t423_test.index(p) for p in t6a_test_pos]]",
                     "t423_train_batch.y[t6a_train_pick]"):
            self.assertIn(line, smoke)
        self.assertNotIn("torch.equal(t6a_inputs.train.x, t423_train_batch.x)", smoke)

    def test_smoke_reports_the_rank_of_each_joint_start(self):
        smoke = cell_source(SMOKE_CELL_ID)
        self.assertIn("head_report.rank < ", smoke)
        self.assertIn("RANK-DEFICIENT", smoke)

    def test_full_execution_is_off_by_default(self):
        printed = run_exe_cell({})
        self.assertIn("skipped", printed)
        self.assertIn("skipped", run_exe_cell({"ABACUS_6A_PERIOD": "validation"}))

    def test_unknown_period_raises(self):
        with self.assertRaisesRegex(ValueError, "ABACUS_6A_PERIOD"):
            run_exe_cell({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "oos", "ABACUS_6A_DEVICE": "cpu"})

    def test_validation_without_the_201_matrix_raises_and_names_it(self):
        with self.assertRaisesRegex(RuntimeError, "#201"):
            run_exe_cell({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation", "ABACUS_6A_DEVICE": "cpu"})

    def test_a_validation_matrix_alone_is_not_approval(self):
        with self.assertRaisesRegex(RuntimeError, "approved selection"):
            run_exe_cell({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation", "ABACUS_6A_DEVICE": "cpu"},
                         {"t6a_validation_matrix": ("candidate",)})

    def test_the_smoke_cell_label_comparisons_hold_across_the_y_shapes(self):
        import ast
        import re

        lines = [ast.unparse(n.test.operand) for n in raise_guards(cell_source(SMOKE_CELL_ID))
                 if re.match(r"torch\.equal\(t6a_inputs\.(train|test)\.y", ast.unparse(n.test.operand))]
        self.assertEqual(len(lines), 3)
        y = torch.arange(5.0)
        batch = SimpleNamespace(y=y, y_mask=y > 0)
        inputs = SimpleNamespace(train=SimpleNamespace(y=y[[1, 3]][:, None]),
                                 test=SimpleNamespace(y=y[[1, 3]][:, None], y_mask=(y > 0)[[1, 3]][:, None]))
        namespace = {"torch": torch, "t6a_inputs": inputs, "t423_train_batch": batch, "t423_test_batch": batch,
                     "t6a_train_pick": [1, 3], "t6a_test_pick": [1, 3]}
        for line in lines:
            comparison = line                                         # evaluated, so the check also holds under python -O
            self.assertTrue(eval(comparison, namespace))              # the cell's comparison holds on [B, 1] against [B]
            self.assertFalse(eval(comparison.replace("[:, 0]", ""), dict(namespace)))   # unsliced, it is False on shape alone

    def gate(self, rows, matrix=None):
        import dataclasses
        import json

        from abacus_core.model.run_specs import enumerate_runs

        matrix = matrix or tuple(sorted(enumerate_runs(horizons=(1,), fold_ids=(0, 1), seeds=(0, 1, 2))))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps([dataclasses.asdict(r) for r in rows(matrix)]))
            return run_exe_cell({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation",
                                 "ABACUS_6A_DEVICE": "cpu",
                                 "ABACUS_6A_APPROVED_SELECTION": str(path)}, {"t6a_validation_matrix": matrix})

    def drive(self, environment, matrix, validation_matrix=None, *, report=(3, 3), exclusions=(), freeze=None,
              preflight_error=None, overrides=None, commit_error=None, forecast=1.0,
              use_registered_device=False, allow_missing_root=False):
        """Run the real EXE cell on stubs; return what it asked the helper, scaler, panels and frames for.

        The test period's freeze is a synthetic record (today's defaults, so its specs are ``matrix``'s
        two cases); ``load_authority`` returns it and ``run_frozen_matrix`` records what it was handed.
        """
        import os
        from collections import namedtuple
        from types import SimpleNamespace
        from unittest import mock

        import numpy as np

        from abacus_core import run_manifest
        from abacus_core.model import aux_labels, run_specs, walkforward
        from abacus_core.run_manifest import RunManifestError
        from abacus_core.seeding import SEEDS
        from abacus_core.tuning import controls, oos
        from abacus_core.tuning.freeze import synthetic_test_freeze

        record = freeze if freeze is not None else synthetic_test_freeze()
        # The cell's default device is the registered CUDA path. These tests run on a
        # machine with no GPU, so a test that is not about that default asks for CPU.
        if "ABACUS_6A_DEVICE" not in environment and not use_registered_device:
            environment = {"ABACUS_6A_DEVICE": "cpu", **environment}
        # A full run with no root is refused before any fit. Tests that complete a run
        # get a throwaway root; the one test of that refusal asks to leave it unset.
        scratch_root = None
        if "ABACUS_6A_ROOT" not in environment and not allow_missing_root:
            scratch_root = tempfile.TemporaryDirectory()
            environment = {**environment, "ABACUS_6A_ROOT": str(Path(scratch_root.name) / "run")}

        month_ends = STUB_MONTH_ENDS

        def fold(fold_id, train, test):
            return SimpleNamespace(fold_id=fold_id, month_ends=month_ends, train_positions=train, test_positions=test,
                                   test_start=month_ends[test[0]])

        folds = {6: [fold(0, (0, 1, 2, 3), (12, 13)), fold(1, (0, 1, 2, 3, 4), (13, 14))],
                 12: [fold(0, (0, 1, 2), (16, 17)), fold(1, (0, 1, 2, 3), (18, 19))]}
        seen = self.seen = SimpleNamespace(frames=[], scalers=[], panels=[], built=[], specs=None, authority=[],
                                           preflight=[], preflight_error=preflight_error, aux_calls=[],
                                           aux_calls_at_run=None, delivered=0, fit_writes=[], fit_reads=[],
                                           panel_writes=[], panel_reads=[], panel_groups=[], commit_calls=[],
                                           batches=[], rewire_report=[], check_graphs=[], worker_device=[])
        EdgeKey = namedtuple("EdgeKey", "arm horizon fold_id n_nodes")
        nodes, seasonal = ("n0", "n1", "n2"), "seasonal"

        def frame(month_end):
            seen.frames.append(month_end)
            return (("frame", month_end),)

        def scaler(table, node_ids, positions):
            seen.scalers.append((table, node_ids, tuple(positions)))
            return ("scaler", table, tuple(positions))

        def panel(table, node_ids, seasonal_, scaler_):
            seen.panels.append((table, scaler_))
            return ("panel", table, scaler_)

        def helper(fold_, horizon, panels, target_frames, target_nodes, edge_index, edge_type, **kwargs):
            seen.built.append(SimpleNamespace(fold=fold_, horizon=horizon, panels=panels, target_frames=target_frames,
                                              edges=(edge_index, edge_type), arm=kwargs["arm"], kwargs=kwargs,
                                              target_nodes=target_nodes))
            return SimpleNamespace()

        def run(specs, inputs_for, *, on_result=None, workers=1, device="cpu"):
            seen.specs, seen.device, seen.cublas = tuple(specs), device, os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            seen.aux_calls_at_run = len(seen.aux_calls)
            keys = list(dict.fromkeys((s.horizon, s.fold_id, s.arm) for s in specs))
            seen.keys = keys
            seen.batches.append((tuple(specs), len(seen.built)))         # each batch, and where its inputs start
            for key in keys:
                inputs_for(key)
            head_report = SimpleNamespace(rank=report[0], n_parameters=report[1])
            results = tuple(SimpleNamespace(spec=s, wall_seconds=3600.0, losses=(0.5,), forecasts=(SimpleNamespace(value=forecast),) * 2,
                                         test_exclusions=exclusions, head_report=head_report, device=device,
                                         peak_device_bytes=int(device == "cuda"), device_class={"device": device, "torch": "t"})
                           for s in specs)
            for result in results:                                    # the real run hands each fit over as it finishes
                seen.delivered += 1
                if on_result is not None:
                    on_result(result)
            return results

        def aux_build(levels, **kwargs):
            seen.aux_calls.append(SimpleNamespace(levels=levels, **kwargs))
            return seen.aux_calls[-1]

        def preflight(device):
            seen.preflight.append((device, len(seen.frames)))
            if seen.preflight_error:
                raise RuntimeError(seen.preflight_error)

        def authority(freeze_path, expect_path):
            seen.authority.append((freeze_path, expect_path))
            return record, "expected"

        def run_frozen(specs, inputs_for, record_, expected, **kwargs):
            seen.authority.append((record_, expected))
            return run(specs, inputs_for, **kwargs)

        def ensemble(results, *, seeds):
            seen.ensemble_seeds = seeds
            return [SimpleNamespace(case=r.spec.case, arm=r.spec.arm, value=f.value, horizon=r.spec.horizon,
                                    fold_id=r.spec.fold_id)
                    for r in results if r.spec.seed == SEEDS[0] for f in r.forecasts]

        def resolver(*, env=None, cwd=None):
            seen.commit_calls.append((cwd, len(seen.frames)))
            if commit_error:
                raise RunManifestError(commit_error)
            return "c" * 40

        def write_fit(result, root, *, code_commit, prereg_hash, freeze_digest, run_id=None):
            path = Path(root) / "fit" / f"{len(seen.fit_writes)}"
            seen.fit_writes.append(SimpleNamespace(spec=result.spec, root=root, code_commit=code_commit, prereg_hash=prereg_hash,
                                                   freeze_digest=freeze_digest, delivered=seen.delivered, path=path))
            return path

        def read_fit(path, *, freeze_digest):
            seen.fit_reads.append((path, freeze_digest))
            return SimpleNamespace()

        def panel_from_ensemble(forecasts, target_frames, *, model_id, config_id):
            seen.panel_groups.append(SimpleNamespace(keys={(f.horizon, f.case) for f in forecasts}, model_id=model_id,
                                                     config_id=config_id))
            return pd.DataFrame({"fold_id": [f.fold_id for f in forecasts], "h": [f.horizon for f in forecasts],
                                 "model_id": model_id, "config_id": config_id})

        def write_panel(panel, mase, root, *, name, period, code_commit, freeze_digest):
            seen.panel_writes.append(SimpleNamespace(panel=panel, mase=mase, root=root, name=name, period=period,
                                                     code_commit=code_commit, freeze_digest=freeze_digest))
            return Path(root) / "panels" / name

        def read_panel(path, *, freeze_digest):
            seen.panel_reads.append((path, freeze_digest))
            return SimpleNamespace(panel=seen.panel_writes[-1].panel)

        def check_graphs(rebuilt, digest, **kwargs):
            seen.check_graphs.append((rebuilt, digest, kwargs))

        def read_digest(path):
            return SimpleNamespace(path=path)

        def worker_device(device):
            seen.worker_device.append(device)
            return {"device": device, "torch": "t"}

        def write_rewire(path, entries, **kwargs):
            seen.rewire_report.append((Path(path), list(entries), kwargs))
            return Path(path)

        namespace = {
            "np": np, "pd": pd, "torch": torch, "budget_hours": run_specs.budget_hours, "HORIZONS": (6, 12),
            "T423_H": 6, "month_ends": month_ends, "t312_folds": folds, "t312_nodes": nodes, "t423_seasonal": seasonal,
            "t423_frame": frame, "fit_node_scaler": scaler, "build_panel_tensor": panel, "EdgeKey": EdgeKey,
            "EDGE_INDEX": {EdgeKey("arm1", h, f, len(nodes)): SimpleNamespace(edge_index=("ei", h, f), edge_type=("et", h, f))
                           for h in (6, 12) for f in (0, 1)},
            "EDGE_CACHE": {},
            "PROJECT_ROOT": Path("/project"), "prereg_digest": lambda root: "prereg-hash",
            "write_fit": write_fit, "read_fit": read_fit, "write_panel": write_panel, "read_panel": read_panel,
            "panel_from_ensemble": panel_from_ensemble, "iter_fits": lambda root: [w.path for w in seen.fit_writes],
            "artefact_dir": lambda root, spec: Path(root) / "fit" / f"{spec.horizon}-{spec.fold_id}-{spec.case}-{spec.seed}",
            "config_digest": lambda config: "digest:" + repr(sorted(config.items())),
            "mase_denominators": pd.DataFrame({"fold_id": [0, 1, 0, 1, 9], "horizon_m": [6, 6, 12, 12, 1],
                                               "mase_denominator": [1.0, 2.0, 3.0, 4.0, 5.0]}),
            "cpi_pi_target_frames": {}, "t425_cpi": 0, "t425b_cpi": {}, "t425b_components": {}, "T425A_LAG": 1,
            "CPI_NODE": "n0", "T6A_AUX_NODES": ("n1", "n2"), "VALIDATION_LABEL_BOUND": "2009-12",
            "t311_policies": {n: {"L_s": 1} for n in nodes}, "t311_first_vintages": {n: f"1990-0{i + 1}-01" for i, n in enumerate(nodes)},
            "t312_d_by_fold": {0: "d0", 1: "d1"}, "t312_z_by_fold": {0: "z0", 1: "z1"}, "t312_overlap": (),
            "candidate_pairs": lambda ids, overlap: (
                [(a, b) for a in ids for b in ids if a != b and frozenset((a, b)) not in map(frozenset, overlap)], []),
            "GRAPH_WORKERS": 1, "fixedb_reference": "fixed-b", "FIXEDB_REF": "floor-30-cache",
            "t6a_aux": SimpleNamespace(
                levels=pd.DataFrame(index=pd.PeriodIndex(month_ends, freq="M"), columns=list(nodes), dtype=float),
                endpoint_known_at=pd.DataFrame(index=pd.PeriodIndex(month_ends, freq="M"), columns=list(nodes)),
                oldest_levels=pd.DataFrame(index=pd.PeriodIndex(month_ends, freq="M"), columns=list(nodes), dtype=float)),
            **(overrides or {}),
            "t6a_matrix": matrix, "t6a_validation_matrix": validation_matrix,
            "t6a_test_ids": {h: tuple(sorted({s.fold_id for s in matrix if s.horizon == h})) for h in {s.horizon for s in matrix}},
        }
        def built_floor_graphs(pair, _definitions, *, ref_cache):
            return tuple(
                SimpleNamespace(floor=floor, horizon=pair.horizon, fold_id=pair.fold.fold_id)
                for floor in (15, 20)
            )

        def graph_from_record(record, _nodes):
            return SimpleNamespace(
                edge_index=("built", record.horizon, record.fold_id, record.floor),
                edge_type=("built-type", record.floor),
            )

        with mock.patch.object(walkforward, "build_joint_fold_inputs_from_histories", helper), \
                mock.patch.object(run_manifest, "resolve_code_commit", resolver), \
                mock.patch.object(aux_labels, "build_auxiliary_labels", aux_build), \
                mock.patch.object(walkforward, "run_matrix", run), mock.patch.object(walkforward, "ensemble", ensemble), \
                mock.patch.object(walkforward, "cuda_preflight", preflight), \
                mock.patch.object(controls, "check_arm1_source_graphs", check_graphs), \
                mock.patch.object(controls, "read_arm1_digest", read_digest), \
                mock.patch.object(controls, "worker_device_class", worker_device), \
                mock.patch.object(controls, "write_rewire_report", write_rewire), \
                mock.patch.object(oos, "load_authority", authority), mock.patch.object(oos, "run_frozen_matrix", run_frozen), \
                mock.patch("abacus_core.tuning.graph.PairFamilyInputs", SimpleNamespace), \
                mock.patch("abacus_core.tuning.graph.load_graph_definitions", _empty_dict), \
                mock.patch("abacus_core.tuning.graph.fixedb_keys_for", lambda _pair, _definitions: set()), \
                mock.patch("abacus_core.tuning.graph.build_graphs_for_floors", built_floor_graphs), \
                mock.patch("abacus_core.model.graph_parallel.parallel_map", lambda fn, keys, _workers: [fn(key) for key in keys]), \
                mock.patch("abacus_core.model.graph_parallel.build_fixedb_refs", lambda *_args, **_kwargs: {}), \
                mock.patch("abacus_core.tuning.bundle.fold_graph_from_record", graph_from_record):
            try:
                printed = run_exe_cell({"ABACUS_6A_WORKERS": "1", **environment}, namespace)
            finally:
                if scratch_root is not None:
                    scratch_root.cleanup()
        return seen, folds, namespace, printed

    def check_the_calls(self, seen, folds, namespace, specs):
        keys = sorted({(s.horizon, s.fold_id, s.arm) for s in specs})
        self.assertEqual(seen.specs, tuple(specs))
        self.assertEqual(seen.keys, sorted(seen.keys))
        self.assertEqual(sorted(seen.keys), keys)
        positions = sorted({p for h, f, _ in keys for p in (*folds[h][f].train_positions, *folds[h][f].test_positions)})
        self.assertEqual(sorted(seen.frames), sorted(STUB_MONTH_ENDS[p] for p in positions))           # frames only for the selected folds
        self.assertEqual(len(seen.built), len(keys))
        for call, (h, fold_id, arm) in zip(seen.built, keys):
            fold = folds[h][fold_id]
            self.assertIs(call.fold, fold)                                                  # this horizon's fold
            self.assertEqual(call.horizon, h)
            self.assertEqual(call.arm, arm)
            self.assertEqual(call.edges, (("ei", h, fold_id), ("et", h, fold_id)))          # this horizon's graph
            frames = {p: ("frame", STUB_MONTH_ENDS[p]) for p in (*fold.train_positions, *fold.test_positions)}
            scaler = ("scaler", frames[fold.test_positions[0]], fold.train_positions)       # one vintage, fitted on train only
            self.assertEqual(call.panels, {p: ("panel", frames[p], scaler) for p in frames})   # each panel from its own frame
        self.assertEqual([s[0] for s in seen.scalers], [("frame", STUB_MONTH_ENDS[folds[h][f].test_positions[0]]) for h, f, _ in keys])
        self.assertEqual([s[2] for s in seen.scalers], [folds[h][f].train_positions for h, f, _ in keys])

    def test_a_valid_validation_selection_runs_only_itself_on_each_horizons_own_inputs(self):
        import dataclasses
        import json

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(sorted(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1), seeds=(0, 1, 2))))
        pick = {"seeds": (0, 1, 2), "cases": ("cpi_only",)}
        selection = enumerate_runs(horizons=(6, 12), fold_ids=(1,), **pick)[::-1] + enumerate_runs(horizons=(6,), fold_ids=(0,), **pick)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps([dataclasses.asdict(r) for r in selection]))
            seen, folds, namespace, printed = self.drive(
                {"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation", "ABACUS_6A_APPROVED_SELECTION": str(path)},
                matrix, matrix)
        self.assertEqual(seen.specs, tuple(sorted(selection)))
        self.assertNotEqual(seen.specs, matrix)
        self.assertEqual({s.horizon for s in seen.specs}, {6, 12})
        self.check_the_calls(seen, folds, namespace, tuple(sorted(selection)))
        self.assertEqual(seen.ensemble_seeds, (0, 1, 2))                         # the seed set validation fitted
        self.assertIn('"period": "validation"', printed)

    def test_the_test_period_runs_the_test_matrix_on_each_horizons_own_inputs(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        seen, folds, namespace, printed = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)
        self.check_the_calls(seen, folds, namespace, tuple(sorted(matrix)))
        self.assertEqual(seen.ensemble_seeds, (0, 1, 2, 3, 4))
        self.assertIn('"period": "test"', printed)

    def test_the_test_period_refuses_to_start_without_a_freeze(self):     # PR-3.12, Heera's C1 on #202
        from abacus_core.model.run_specs import enumerate_runs

        with self.assertRaisesRegex(RuntimeError, "verified freeze"):
            self.drive({"ABACUS_6A_FULL": "1"}, tuple(enumerate_runs(horizons=(6,), fold_ids=(0,))))
        self.assertEqual(self.seen.frames, [])

    def retuned_freeze(self, df_floor):
        """The synthetic freeze with every cell moved to head A6 (6, 12), neural N2 and ``df_floor`` (each keeps its own lambda)."""
        import dataclasses

        from abacus_core.tuning.freeze import SelectedConfig, synthetic_test_freeze
        from abacus_core.tuning.registry import HEAD_PROFILES, NEURAL_PROFILES

        base = synthetic_test_freeze()
        return dataclasses.replace(base, cells=tuple(
            dataclasses.replace(
                c, graph=dataclasses.replace(c.graph, df_floor=df_floor),
                selected=SelectedConfig(head=HEAD_PROFILES[5], neural=NEURAL_PROFILES[1],
                                        lambda_weight=c.selected.lambda_weight, df_floor=df_floor))
            for c in base.cells))

    def test_the_test_period_fits_the_freezes_settings_through_its_gate(self):
        from abacus_core.model.run_specs import enumerate_runs

        record = self.retuned_freeze(30)
        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, freeze=record)[0]
        self.assertEqual(seen.authority, [("freeze.json", "expect.json")] * 2 + [(record, "expected")])   # 6a-root, then 6a.EXE
        self.assertEqual({(s.hidden, s.epochs, s.short_lag_count, s.volatility_window, s.df_floor) for s in seen.specs},
                         {(32, 40, 6, 12, 30)})
        self.assertEqual(len(seen.specs), len(matrix))
        for call in seen.built:                                          # the inputs carry the frozen head, so fit_one agrees
            self.assertEqual({k: call.kwargs[k] for k in ("n_short_lags", "sd_window", "df_floor")},
                             {"n_short_lags": 6, "sd_window": 12, "df_floor": 30})

    def test_each_batch_builds_its_inputs_at_its_own_floor_and_head(self):
        import dataclasses

        from abacus_core.model.run_specs import enumerate_runs
        from abacus_core.tuning.registry import HEAD_PROFILES

        # forecast_all at floor 15, head A6 (6, 12); cpi_only at floor 30, head A1 (1, 6)
        fifteen, thirty = self.retuned_freeze(15), self.retuned_freeze(30)
        record = dataclasses.replace(fifteen, cells=tuple(
            f if f.cell.supervision == "forecast_all"
            else dataclasses.replace(t, selected=dataclasses.replace(t.selected, head=HEAD_PROFILES[0]))
            for f, t in zip(fifteen.cells, thirty.cells)))
        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, freeze=record)[0]
        self.assertEqual(len(seen.batches), 2)
        ends = [start for _, start in seen.batches[1:]] + [len(seen.built)]
        for (specs, start), end in zip(seen.batches, ends):
            (floor, lags, window), = {(s.df_floor, s.short_lag_count, s.volatility_window) for s in specs}
            self.assertGreater(end, start)
            for call in seen.built[start:end]:
                self.assertEqual((call.kwargs["df_floor"], call.kwargs["n_short_lags"], call.kwargs["sd_window"]),
                                 (floor, lags, window))
        self.assertEqual(len({specs[0].df_floor for specs, _ in seen.batches}), 2)
        self.assertEqual(len({specs[0].short_lag_count for specs, _ in seen.batches}), 2)

    def test_an_arm1_freeze_at_another_df_floor_is_built_before_the_frames(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, freeze=self.retuned_freeze(15))[0]
        self.assertTrue(seen.frames)                                         # the frames follow the graph, they are not skipped
        self.assertTrue(seen.built)
        for call in seen.built:
            self.assertEqual(call.edges, (("built", 6, 0, 15), ("built-type", 15)))
            self.assertEqual(call.kwargs["df_floor"], 15)

    def test_control_arms_rewire_or_empty_and_record_the_provenance(self):
        from types import SimpleNamespace

        from abacus_core.experiment_contracts import EdgeSet, last_label_eligible_origin
        from abacus_core.model.edges import EdgeKey, build_edge_index
        from abacus_core.model.run_specs import enumerate_runs
        from abacus_core.timing import FoldWindow

        nodes = tuple(f"n{index}" for index in range(6))
        def window(horizon):
            return FoldWindow(
                train_positions=tuple(range(14)), validation_positions=(), test_positions=(20, 21),
                purge_positions=(14, 15, 16, 17, 18), embargo_positions=(19,),
                month_ends=STUB_MONTH_ENDS, policy_identity="a" * 64, fold_id=0,
            )
        def source(horizon):
            fold = window(horizon)
            return EdgeSet(
                fold=fold, edges=tuple((f"n{index}", f"n{(index + 1) % len(nodes)}") for index in range(len(nodes))),
                estimator="correlation", arm="arm1",
                lag_order=1, estimation_start=fold.train_start,
                estimation_end=last_label_eligible_origin(fold, horizon), horizon=horizon,
            )
        source6, source12 = source(6), source(12)
        source_index6, source_index12 = build_edge_index(source6, nodes), build_edge_index(source12, nodes)
        levels = pd.DataFrame(index=pd.PeriodIndex(STUB_MONTH_ENDS, freq="M"), columns=list(nodes), dtype=float)
        overrides = {
            "t312_folds": {6: [window(6)], 12: [window(12)]},
            "t312_nodes": nodes,
            "EDGE_INDEX": {
                EdgeKey("arm1", 6, 0, len(nodes)): source_index6,
                EdgeKey("arm1", 12, 0, len(nodes)): source_index12,
            },
            "EDGE_CACHE": {
                (0, 6): {"edgeset": source6, "record": {"fallback": True}},
                (0, 12): {"edgeset": source12, "record": {"fallback": True}},
            },
            "t311_policies": {node: {"L_s": 1} for node in nodes},
            "t311_first_vintages": {node: "1990-01-01" for node in nodes},
            "T6A_AUX_NODES": ("n1", "n2"),
            "t6a_aux": SimpleNamespace(levels=levels, endpoint_known_at=levels.copy(), oldest_levels=levels.copy()),
        }
        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        seen = self.drive(
            {"ABACUS_6A_FULL": "1", "ABACUS_6A_ARMS": "arm4,arm5",
             "ABACUS_6A_ARM1_DIGEST": "digest.json", **FROZEN},
            matrix, overrides=overrides,
        )[0]

        self.assertTrue(seen.check_graphs)
        self.assertIn("cpu", seen.worker_device)
        arm4 = [call for call in seen.built if call.arm == "arm4"]
        arm5 = [call for call in seen.built if call.arm == "arm5"]
        self.assertTrue(arm4)
        self.assertTrue(arm5)
        for call in arm4:
            self.assertIsInstance(call.edges[0], torch.Tensor)
            self.assertEqual(tuple(call.edges[0].shape), (2, len(nodes)))
            self.assertNotEqual(call.edges[0].tolist(), source_index6.edge_index.tolist())
        for call in arm5:
            self.assertEqual(tuple(call.edges[0].shape), (2, 0))
        entries = seen.rewire_report[0][1]
        by_arm = {entry["arm"]: entry for entry in entries}
        self.assertEqual(by_arm["arm4"]["source_estimator"], "correlation")
        self.assertTrue(by_arm["arm4"]["source_fallback"])
        self.assertEqual(by_arm["arm4"]["source_lag_order"], 1)
        self.assertRegex(by_arm["arm4"]["source_graph_digest"], r"^[0-9a-f]{64}$")
        self.assertTrue(by_arm["arm5"]["empty_graph"])
        self.assertEqual({write.name for write in seen.panel_writes}, {"stgnn-arm4", "stgnn-arm5"})

    def test_validation_rejects_control_arms(self):
        with self.assertRaisesRegex(ValueError, "test-only"):
            run_exe_cell({
                "ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation",
                "ABACUS_6A_ARMS": "arm4", "ABACUS_6A_DEVICE": "cpu",
            })

    def test_exe_runs_both_cases_with_aux(self):                       # #77, D-062: the labels are built, so forecast_all runs
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)[0]
        self.assertEqual({s.case for s in seen.specs}, {"cpi_only", "forecast_all"})
        self.assertEqual(len(seen.specs), len(matrix))
        self.assertIn('T6A_CASES = ("cpi_only", "forecast_all")', cell_source(EXE_CELL_ID))

    def approved(self, rows):
        import dataclasses
        import json

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(sorted(enumerate_runs(horizons=(6,), fold_ids=(0, 1), seeds=(0, 1, 2))))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps([dataclasses.asdict(r) for r in rows(matrix)]))
            return self.drive({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation",
                               "ABACUS_6A_APPROVED_SELECTION": str(path)}, matrix, matrix)[0]

    def test_exe_accepts_cpi_only_only_selection(self):
        for case in ("cpi_only", "forecast_all"):
            with self.subTest(case=case):
                seen = self.approved(lambda m: [s for s in m if s.fold_id == 0 and s.case == case])
                self.assertEqual({s.case for s in seen.specs}, {case})
                self.assertEqual(len(seen.specs), 3)

    def test_exe_refuses_incomplete_seeds_per_case(self):
        with self.assertRaisesRegex(ValueError, "all three validation seeds"):
            self.approved(lambda m: [s for s in m if s.fold_id == 0 and (s.case == "cpi_only" or s.seed != 2)])

    def test_6a_inputs_pass_auxiliary_labels(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        seen, folds, namespace, _ = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)
        self.assertEqual(len(seen.built), 4)
        for call in seen.built:
            labels = call.kwargs["auxiliary"]
            self.assertEqual((labels.horizon, labels.label_known_by), (call.horizon, call.fold.test_start))
            self.assertEqual((labels.target_node, labels.auxiliary_nodes), ("n0", ("n1", "n2")))
            self.assertIs(labels.levels, namespace["t6a_aux"].levels)
            self.assertIs(labels.endpoint_known_at, namespace["t6a_aux"].endpoint_known_at)
            self.assertIs(labels.proxy_oldest_levels, namespace["t6a_aux"].oldest_levels)
            self.assertIs(labels.proxy_first_vintage, namespace["t311_first_vintages"])   # one source for builder and labels
            self.assertEqual(labels.proxy_nodes, ("n0", "n1", "n2"))
            self.assertEqual(labels.label_bound, pd.Period("2002-06", "M"))           # test period: the last grid month

    def test_6a_validation_labels_stop_at_the_validation_bound(self):
        import dataclasses
        import json

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(sorted(enumerate_runs(horizons=(6,), fold_ids=(0, 1), seeds=(0, 1, 2))))
        selection = enumerate_runs(horizons=(6,), fold_ids=(0,), seeds=(0, 1, 2), cases=("cpi_only",))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps([dataclasses.asdict(r) for r in selection]))
            seen = self.drive({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation",
                               "ABACUS_6A_APPROVED_SELECTION": str(path)}, matrix, matrix)[0]
        self.assertEqual({c.label_bound for c in seen.aux_calls}, {"2009-12"})

    def test_6a_aux_levels_on_the_fold_grid(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        aux = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)[2]["t6a_aux"]
        for frame in ("levels", "endpoint_known_at", "oldest_levels"):
            with self.subTest(frame=frame):
                shifted = SimpleNamespace(**vars(aux))
                setattr(shifted, frame, getattr(aux, frame).iloc[1:])
                with self.assertRaises(ValueError):
                    self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, overrides={"t6a_aux": shifted})
                self.assertEqual(self.seen.frames, [])

    def test_6a_cpi_column_matches_the_target(self):
        import ast

        source = cell_source(SMOKE_CELL_ID)
        checks = [n for n in raise_guards(source) if "np.allclose" in ast.unparse(n.test)
                  and "t6a_cpi_target" in ast.unparse(n.test)]
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].body[0].exc.func.id, "ValueError")                 # an input check
        (allclose,) = [n for n in ast.walk(checks[0].test) if isinstance(n, ast.Call) and ast.unparse(n.func) == "np.allclose"]
        self.assertEqual({k.arg: k.value.value for k in allclose.keywords}, {"rtol": 1e-6})
        self.assertIn("cpi_pi_target_frames.items()", source)
        self.assertIn('t6a_frame["target_value"]', source)
        self.assertIn("t6a_aux.levels", source)

    def test_6a_label_margin_covers_publication_lag(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)                        # the stub gap is 2 to 3 months, so a lag of 2 passes
        policies = {"n0": {"L_s": 1}, "n1": {"L_s": 2}, "n2": {"L_s": 2}}
        self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, overrides={"t311_policies": policies})
        with self.assertRaisesRegex(ValueError, "publication lag"):
            self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, overrides={
                "t311_policies": {"n0": {"L_s": 1}, "n1": {"L_s": 1}, "n2": {"L_s": 4}}})
        self.assertEqual(self.seen.frames, [])

    def test_aux_cell_pins_the_nulled_count(self):
        import ast

        tree = ast.parse(cell_source(SMOKE_CELL_ID))
        pins = [n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "T6A_NULLED_CELLS"]
        self.assertEqual(pins, [5])

        def compares_the_count(test):
            return (isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.NotEq)
                    and {ast.dump(test.left), ast.dump(test.comparators[0])} == {
                        ast.dump(ast.parse("len(t6a_aux.nulled_cells)", mode="eval").body),
                        ast.dump(ast.parse("T6A_NULLED_CELLS", mode="eval").body)})

        guards = [n for n in ast.walk(tree) if isinstance(n, ast.If) and compares_the_count(n.test)
                  and any(isinstance(m, ast.Raise) for m in n.body)]
        self.assertEqual(len(guards), 1)

    def test_exe_and_smoke_cells_have_no_bare_assert(self):
        import ast

        for cell_id in (EXE_CELL_ID, SMOKE_CELL_ID, "t6a5-run"):
            with self.subTest(cell=cell_id):
                self.assertEqual([n.lineno for n in ast.walk(ast.parse(cell_source(cell_id))) if isinstance(n, ast.Assert)], [])

    def test_smoke_cell_raises_a_typed_error_per_kind_of_check(self):
        import ast

        kinds = {ast.unparse(n.body[0].exc.func) for n in raise_guards(cell_source(SMOKE_CELL_ID))
                 if isinstance(n.body[0].exc, ast.Call)}
        self.assertEqual(kinds, {"ValueError", "RuntimeError"})
        results = [n for n in raise_guards(cell_source(SMOKE_CELL_ID)) if "t6a_results" in ast.unparse(n.test)]
        self.assertTrue(results)
        self.assertEqual({n.body[0].exc.func.id for n in results}, {"RuntimeError"})     # post-run results

    def test_exe_refuses_non_finite_forecasts(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with self.assertRaises(RuntimeError):
            self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, forecast=float("nan"))

    def test_6a_target_nodes_by_name(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, overrides={"T6A_AUX_NODES": ("n2", "n1")})[0]
        self.assertEqual({call.target_nodes for call in seen.built}, {(0, 2, 1)})     # by name, not by position

    def test_6a_always_builds_aux(self):
        import ast

        from abacus_core.model.run_specs import enumerate_runs

        for cell_id in (SMOKE_CELL_ID, EXE_CELL_ID):
            with self.subTest(cell=cell_id):
                tree = ast.parse(cell_source(cell_id))
                calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == HELPER]
                (keyword,) = [k for k in calls[0].keywords if k.arg == "auxiliary"]
                self.assertIsInstance(keyword.value, (ast.Call, ast.Subscript))      # the labels themselves: never None, never conditional
        smoke_guards = [
            n for n in ast.walk(ast.parse(cell_source(SMOKE_CELL_ID)))
            if isinstance(n, ast.If)
            and any(
                isinstance(c, ast.Call) and getattr(c.func, "id", "") in {"first_release_levels", "build_auxiliary_labels"}
                for c in ast.walk(n)
            )
        ]
        self.assertEqual(smoke_guards, [])                                           # smoke cell always builds t6a_aux and aux labels, even under sentinel
        guards = [n for n in ast.walk(ast.parse(cell_source(EXE_CELL_ID))) if isinstance(n, ast.If)
                  and any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == "build_auxiliary_labels"
                          for c in ast.walk(n))]
        self.assertEqual(
            [ast.unparse(g.test) for g in guards],
            ["os.environ.get('ABACUS_6A_FULL') == '1' and os.environ.get('ABACUS_6A_SENTINEL') != '1'"],
        )

        # With ABACUS_6A_SENTINEL=1, the 6a.EXE full-run branch is skipped while t6a_aux stays built;
        # combining ABACUS_6A_FULL=1 and ABACUS_6A_SENTINEL=1 is rejected upfront by the authority cell.
        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        seen, _, namespace, printed = self.drive({"ABACUS_6A_SENTINEL": "1"}, matrix)
        self.assertIsNone(seen.specs)
        self.assertEqual(seen.frames, [])
        self.assertEqual(seen.built, [])
        self.assertEqual(seen.aux_calls, [])
        self.assertIn("6a.EXE: skipped", printed)
        self.assertIsNotNone(namespace["t6a_aux"])
        with self.assertRaisesRegex(ValueError, "ABACUS_6A_SENTINEL"):
            self.drive({"ABACUS_6A_FULL": "1", "ABACUS_6A_SENTINEL": "1", **FROZEN}, matrix)

    def test_6a_aux_labels_built_before_the_fork(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)[0]
        self.assertEqual(seen.aux_calls_at_run, 4)                                   # one per (h, fold), before any fit
        self.assertEqual(len(seen.aux_calls), 4)                                     # not rebuilt per arm or per fit

    def test_an_existing_output_root_fails_before_any_frame_is_built(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_ROOT": directory}, matrix)
        self.assertEqual(self.seen.frames, [])
        self.assertIsNone(self.seen.specs)

    def test_the_run_reports_exclusions_and_rank_deficient_folds(self):
        import json

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0,)))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            _, _, _, printed = self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_ROOT": str(out)}, matrix,
                                          report=(2, 3), exclusions=("one", "two"))
            timing = json.loads((out / "timing.json").read_text())
            self.assertTrue({"ensemble.csv", "timing.json"} <= {p.name for p in out.iterdir()})   # fits and the panel are the new tests'
            self.assertEqual(pd.read_csv(out / "ensemble.csv").columns.tolist(), ["case", "arm", "value", "horizon", "fold_id"])   # the stub's own columns
        self.assertEqual(timing["test_exclusions"], 2 * 2)                       # per horizon-fold pair, once per case-seed
        self.assertEqual(timing["rank_deficient"], [{"horizon": 6, "fold_id": 0, "arm": "arm1"},
                                                    {"horizon": 12, "fold_id": 0, "arm": "arm1"}])
        self.assertEqual(printed.count("RANK-DEFICIENT joint OLS start:"), len(matrix))          # both cases fit
        self.assertEqual((timing["device"], timing["gpu_hours"], timing["device_class"]["device"]), ("cpu", 0.0, "cpu"))
        self.assertIn("fit_hours", timing)
        self.assertNotIn("fit_cpu_hours", timing)                                # the label was wrong on a CUDA run
        clean = self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix)[3]
        self.assertNotIn("RANK-DEFICIENT", clean)
        self.assertIn('"rank_deficient": []', clean)

    def with_root(self, environment, matrix, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            result = self.drive({"ABACUS_6A_FULL": "1", "ABACUS_6A_ROOT": str(out), **environment}, matrix, **kwargs)
        return result, out

    def test_exe_streams_every_fit_to_the_root(self):
        from abacus_core.model.run_specs import enumerate_runs
        from abacus_core.tuning.freeze import synthetic_test_freeze

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0,)))
        record = synthetic_test_freeze()
        (seen, *_), out = self.with_root(FROZEN, matrix, freeze=record)
        self.assertEqual([w.spec for w in seen.fit_writes], list(seen.specs))
        self.assertEqual([w.delivered for w in seen.fit_writes], list(range(1, len(seen.specs) + 1)))   # one per on_result, not at the end
        for write in seen.fit_writes:
            self.assertEqual((write.root, write.code_commit, write.prereg_hash, write.freeze_digest),
                             (out, "c" * 40, "prereg-hash", record.freeze_digest))
        self.assertTrue(record.freeze_digest)

    def test_exe_validation_fits_write_without_a_freeze(self):
        import dataclasses
        import json

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(sorted(enumerate_runs(horizons=(6,), fold_ids=(0,), seeds=(0, 1, 2))))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps([dataclasses.asdict(r) for r in matrix]))
            (seen, *_), _ = self.with_root({"ABACUS_6A_PERIOD": "validation", "ABACUS_6A_APPROVED_SELECTION": str(path)},
                                           matrix, validation_matrix=matrix)
        self.assertEqual(len(seen.fit_writes), len(matrix))
        self.assertEqual({w.freeze_digest for w in seen.fit_writes}, {None})
        (panel,) = seen.panel_writes
        self.assertEqual((panel.period, panel.freeze_digest), ("validation", None))
        self.assertEqual(seen.panel_reads[0][1], None)

    def test_exe_writes_one_scored_panel_per_run(self):
        from abacus_core.model.run_specs import enumerate_runs
        from abacus_core.tuning.freeze import synthetic_test_freeze

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        record = synthetic_test_freeze()
        (seen, *_), out = self.with_root(FROZEN, matrix, freeze=record)
        (panel,) = seen.panel_writes
        self.assertEqual((panel.name, panel.period, panel.root, panel.code_commit, panel.freeze_digest),
                         ("stgnn", "test", out, "c" * 40, record.freeze_digest))
        self.assertEqual(panel.mase.columns.tolist(), ["fold_id", "h", "scale"])
        self.assertEqual(sorted(zip(panel.mase["fold_id"], panel.mase["h"], panel.mase["scale"])),
                         [(0, 6, 1.0), (0, 12, 3.0), (1, 6, 2.0), (1, 12, 4.0)])   # (fold 9, h 1) is not in the panel
        for group in seen.panel_groups:                                              # each group's config_id digests its own specs' hyperparameters
            (config,) = {tuple(sorted(s.hyperparameters.items())) for s in seen.specs
                         if (s.horizon, s.case) in group.keys}
            self.assertEqual(group.config_id, "digest:" + repr(sorted(config)))
        self.assertEqual(sorted(g.keys.pop() for g in seen.panel_groups), sorted((h, c) for h in (6, 12) for c in ("cpi_only", "forecast_all")))
        self.assertEqual({g.model_id for g in seen.panel_groups}, {"stgnn"})
        self.assertEqual(seen.panel_reads, [(out / "panels" / "stgnn", record.freeze_digest)])
        self.assertEqual(len(seen.fit_reads), 1)                                     # one fit round-trips
        self.assertEqual(seen.fit_reads[0][1], record.freeze_digest)

    def test_exe_refuses_two_configs_in_one_cell(self):
        import dataclasses
        import json

        from abacus_core.model.run_specs import enumerate_runs

        base = tuple(sorted(enumerate_runs(horizons=(6,), fold_ids=(0, 1), seeds=(0, 1, 2), cases=("cpi_only",))))
        other = tuple(dataclasses.replace(s, lr=0.001) if s.fold_id == 1 else s for s in base)
        self.assertNotEqual(base[0].lr, 0.001)
        matrix = tuple(sorted(set(base) | set(other)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps([dataclasses.asdict(r) for r in other]))
            with self.assertRaisesRegex(ValueError, "more than one configuration"):
                self.with_root({"ABACUS_6A_PERIOD": "validation", "ABACUS_6A_APPROVED_SELECTION": str(path)}, matrix,
                               validation_matrix=matrix)
        self.assertEqual(self.seen.panel_writes, [])
        self.assertEqual((self.seen.frames, self.seen.fit_writes), ([], []))         # refused before any frame or fit

    def test_exe_refuses_a_missing_mase_scale_before_any_fit(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6, 12), fold_ids=(0, 1)))
        for bad in (float("nan"), 0.0, None):                                        # None drops the pair; the others are unusable scales
            with self.subTest(scale=bad):
                rows = {"fold_id": [0, 1, 0], "horizon_m": [6, 6, 12], "mase_denominator": [1.0, 2.0, 3.0]}
                if bad is not None:
                    rows = {"fold_id": [0, 1, 0, 1], "horizon_m": [6, 6, 12, 12], "mase_denominator": [1.0, 2.0, 3.0, bad]}
                with self.assertRaisesRegex(ValueError, r"MASE scale.*\(1, 12\)"):
                    self.with_root(FROZEN, matrix, overrides={"mase_denominators": pd.DataFrame(rows)})
                self.assertEqual(self.seen.frames, [])
                self.assertEqual(self.seen.fit_writes, [])

    def test_exe_refuses_a_short_stored_panel(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))

        def short(path, *, freeze_digest):
            return SimpleNamespace(panel=pd.DataFrame({"fold_id": []}))

        with self.assertRaisesRegex(RuntimeError, "stored panel holds 0 rows"):
            self.with_root(FROZEN, matrix, overrides={"read_panel": short})

    def test_exe_refuses_a_root_with_too_few_fits(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with self.assertRaisesRegex(RuntimeError, "one fit per spec"):
            self.with_root(FROZEN, matrix, overrides={"iter_fits": lambda root: []})

    def test_exe_unresolvable_commit_fails_before_frames(self):
        from abacus_core.model.run_specs import enumerate_runs
        from abacus_core.run_manifest import RunManifestError

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with self.assertRaises(RunManifestError):
            self.with_root(FROZEN, matrix, commit_error="no commit")
        self.assertEqual(self.seen.frames, [])
        self.assertEqual(self.seen.commit_calls, [(Path("/project"), 0)])

    def test_exe_without_root_writes_nothing(self):
        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with self.assertRaisesRegex(ValueError, "needs an output root"):
            self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, allow_missing_root=True)
        self.assertEqual((seen := self.seen).fit_writes, [])
        self.assertEqual(seen.panel_writes, [])
        self.assertEqual(seen.commit_calls, [])

    def test_the_device_comes_from_the_environment_and_a_bad_one_raises_before_any_fit(self):
        from unittest import mock

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        # DU-008 and Amendment 4: the registered path is CUDA, so that is the default.
        with mock.patch("torch.cuda.is_available", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
            self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, use_registered_device=True)
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(
                self.drive({"ABACUS_6A_FULL": "1", **FROZEN}, matrix, use_registered_device=True)[0].device,
                "cuda",
            )
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(
                self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_DEVICE": "cpu"}, matrix)[0].device,
                "cpu",
            )
        with self.assertRaisesRegex(ValueError, "device"):
            self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_DEVICE": "tpu"}, matrix)
        self.assertEqual(self.seen.frames, [])                                   # no frame was built first
        with mock.patch("torch.cuda.is_available", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
            self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_DEVICE": "cuda"}, matrix)
        self.assertEqual((self.seen.frames, self.seen.specs), ([], None))

    def test_the_kernel_preflight_runs_before_any_frame_and_a_failure_stops_the_run(self):
        from unittest import mock

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with mock.patch("torch.cuda.is_available", return_value=True):
            seen = self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_DEVICE": "cuda"}, matrix)[0]
            self.assertEqual(seen.preflight, [("cuda", 0)])                      # asked for cuda, before the first frame
            with self.assertRaisesRegex(RuntimeError, "no kernel"):
                self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_DEVICE": "cuda"}, matrix, preflight_error="no kernel")
        self.assertEqual((self.seen.frames, self.seen.specs), ([], None))

    def test_a_cuda_run_fits_on_cuda_inside_the_determinism_settings_and_reports_that_device(self):
        import json
        from unittest import mock

        from abacus_core.model.run_specs import enumerate_runs

        matrix = tuple(enumerate_runs(horizons=(6,), fold_ids=(0,)))
        with mock.patch("torch.cuda.is_available", return_value=True):
            seen, _, _, printed = self.drive({"ABACUS_6A_FULL": "1", **FROZEN, "ABACUS_6A_DEVICE": "cuda"}, matrix)
        timing = json.loads(printed.split("6a.EXE timing: ")[1].splitlines()[0])
        self.assertEqual(seen.device, "cuda")                                    # run_matrix got the device
        self.assertEqual(seen.cublas, ":4096:8")                                 # and ran inside cuda_determinism
        self.assertEqual((timing["device"], timing["device_class"]["device"]), ("cuda", "cuda"))   # device_timing got it too
        self.assertGreater(timing["fit_hours"], 1.0)                             # the fits' own seconds, summed
        self.assertEqual(timing["gpu_hours"], 0.0)                               # the rented basis is the stage's wall clock, here ~0
        self.assertNotIn("fit_cpu_hours", timing)

    def test_a_bad_validation_selection_raises_before_any_fit(self):
        from abacus_core.model.run_specs import enumerate_runs

        outside = tuple(enumerate_runs(horizons=(1,), fold_ids=(20,), cases=("cpi_only",)))
        seed_3 = tuple(enumerate_runs(horizons=(1,), fold_ids=(0,), cases=("cpi_only",)))     # seeds 0-4
        cases = {
            "the approved selection is empty": lambda m: [],
            "repeats a spec": lambda m: [*m[:3], m[0]],
            "outside the validation matrix": lambda m: outside,
            "outside the validation matrix ": lambda m: seed_3,                    # seed 3 is never a validation fit
            "all three validation seeds": lambda m: [s for s in m if s.fold_id == 0
                                                                           and s.case == "cpi_only" and s.seed != 2],
            "all three validation seeds ": lambda m: [   # one fold complete, one not
                s for s in m if s.case == "cpi_only" and (s.fold_id == 0 or s.seed != 2)],
        }
        for message, rows in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message.strip()):
                self.gate(rows)

    BUNDLE_KEY = (33, 4)                                   # a fixed-b (n, L) key only discovery can supply

    def run_bundle_cell(self, final_edges, *, screen=None, graph_workers=1, parallel=None, extra_patches=None):
        """Run 6a.PREGATE2-run on two planted folds; returns the keys the reference cache was built for."""
        import collections
        from unittest import mock

        from abacus_core.model.run_specs import DF_FLOOR

        horizons, key = (1, 3), self.BUNDLE_KEY
        folds = {h: [SimpleNamespace(fold_id=i, train_positions=(0,), test_positions=(1,)) for i in range(2)]
                 for h in horizons}
        built_for = []
        ref_keys = []

        def refs(keys, _reference_fn, _workers, _existing, verify=()):
            ref_keys.append(set(keys))
            return {k: "ref" for k in keys}

        def graphs(pair, _definitions, *, ref_cache):
            if key not in ref_cache:                       # a read-only cache raises on a key nobody discovered
                raise KeyError(key)
            built_for.append((pair.horizon, pair.fold.fold_id))
            return tuple(SimpleNamespace(floor=f, horizon=pair.horizon, fold_id=pair.fold.fold_id,
                                         final_edges=[("a", "b"), ("b", "c")]) for f in (15, 20, DF_FLOOR))

        namespace = {
            "time": __import__("time"), "pd": pd, "HORIZONS": horizons, "GRAPH_WORKERS": graph_workers, "fixedb_reference": "fixed-b",
            "FIXEDB_REF": {}, "CPI_NODE": "a", "t312_nodes": ["a", "b", "c"], "t312_overlap": (), "t312_folds": folds,
            "t312_d_by_fold": collections.defaultdict(str), "t312_z_by_fold": collections.defaultdict(str),
            "FINAL_EDGES": final_edges, "month_ends": [0, 1], "t423_frame": lambda _m: (None,),
            "t423_seasonal": frozenset(), "t425b_cpi": collections.defaultdict(str),
            "t425b_components": collections.defaultdict(str), "T425A_LAG": 1, "t6a_target_nodes": (0,),
            "VALIDATION_LABEL_BOUND": "2009-12", "t311_first_vintages": {}, "PROJECT_ROOT": Path("/p"),
            "t6a_aux": SimpleNamespace(levels=None, oldest_levels=None, endpoint_known_at={"a": [0, 1]}),
        }
        patches = {
            "abacus_core.tuning.graph.PairFamilyInputs": SimpleNamespace,
            "abacus_core.tuning.graph.load_graph_definitions": _empty_dict,
            "abacus_core.tuning.graph.fixedb_keys_for": lambda _pair, _definitions: frozenset({key}),
            "abacus_core.tuning.graph.build_graphs_for_floors": graphs,
            "abacus_core.tuning.protocol.FIRST_TEST_FOLD_ID": 2,
            "abacus_core.model.graph_parallel.parallel_map": parallel or (lambda fn, items, _workers: [fn(i) for i in items]),
            "abacus_core.model.graph_parallel.build_fixedb_refs": refs,
            "abacus_core.model.graph_parallel.environment_record": _empty_dict,
            "abacus_core.model.walkforward.map_forked": lambda fn, items, _workers: [None for _ in items],
            "abacus_core.tuning.bundle.fold_graph_from_record": lambda record, _nodes: record,
            "abacus_core.tuning.bundle.write_bundle": lambda *_a, **_k: "digest",
            "abacus_core.tuning.bundle.load_bundle": lambda _out: SimpleNamespace(
                manifest=SimpleNamespace(content_digest="digest"), graph_digests=range(3 * 4)),
            "abacus_core.tuning.providers.CanonicalInputs": SimpleNamespace,
        }
        with contextlib.ExitStack() as stack:
            for target, value in {**patches, **(extra_patches or {})}.items():
                stack.enter_context(mock.patch(target, value))
            environment = {"ABACUS_6A_BUNDLE": "/out", "ABACUS_6A_COMMIT": "c" * 40}
            if screen is not None:
                environment["ABACUS_6A_SCREEN"] = screen
            run_cell("pregate2-run", environment, namespace)
        return ref_keys, built_for

    def test_the_bundle_cell_discovers_fixedb_keys_before_the_read_only_build(self):
        ref_keys, built_for = self.run_bundle_cell({})
        self.assertEqual(ref_keys, [{self.BUNDLE_KEY}])
        self.assertEqual(sorted(built_for), [(h, i) for h in (1, 3) for i in range(2)])

    def test_the_bundle_cell_checks_floor_30_edges_against_the_notebooks_graph(self):
        agree = {(0, 1): (SimpleNamespace(edges=[("b", "c"), ("a", "b")]),)}      # same edges, another order
        self.run_bundle_cell(agree)
        disagree = {(0, 1): (SimpleNamespace(edges=[("a", "b")]),)}
        with self.assertRaises(AssertionError):
            self.run_bundle_cell(disagree)

    def test_the_power_bundle_cell_builds_every_graph_on_the_graph_workers(self):
        calls, built, written, inside = [], [], [], [False]

        def recorder(fn, items, workers):
            calls.append((workers, list(items)))
            inside[0] = True
            try:
                return [fn(i) for i in items]
            finally:
                inside[0] = False

        def fake_build(pair, _definitions):
            self.assertTrue(
                inside[0], "build_power_graphs_for_floors must be called from inside parallel_map",
            )
            built.append((pair.horizon, pair.fold.fold_id))
            return tuple(
                SimpleNamespace(
                    floor=floor, horizon=pair.horizon, fold_id=pair.fold.fold_id,
                    final_edges=[("a", "b")],
                )
                for floor in (15, 20, 30)
            )

        def fake_write(_inputs, records, *_args, **_kwargs):
            written.extend((r.horizon, r.fold_id, r.floor) for r in records)
            return "digest"

        def forbid_single(*_args, **_kwargs):
            raise AssertionError("power bundle must use build_power_graphs_for_floors")

        self.run_bundle_cell(
            {}, screen="power", graph_workers=7, parallel=recorder,
            extra_patches={
                "abacus_core.tuning.power_screen.build_power_graphs_for_floors": fake_build,
                "abacus_core.tuning.power_screen.build_power_graph": forbid_single,
                "abacus_core.tuning.bundle.write_bundle": fake_write,
            },
        )

        self.assertEqual(len(calls), 1)
        workers, items = calls[0]
        self.assertEqual(workers, 7)
        self.assertEqual(items, [(h, i) for h in (1, 3) for i in range(2)])
        self.assertEqual(built, [(h, i) for h in (1, 3) for i in range(2)])
        self.assertEqual(written, [(h, i, f) for h in (1, 3) for i in range(2) for f in (15, 20, 30)])

    def test_the_power_test_branch_prebuilds_its_graphs_on_the_graph_workers(self):
        source = cell_source("t6a-exe-run")
        branch = source.index('if T6A_SCREEN == "power" and T6A_PERIOD == "test":')
        launch = source.index("t6a_full = t6a_launch(", branch)
        body = source[branch:launch]
        self.assertIn("t6a_power_jobs, GRAPH_WORKERS", body)
        self.assertIn("parallel_map(", body)
        # DU-015: no test p-value before the launcher's feasibility gate, which runs before its first callback.
        self.assertGreater(body.index("parallel_map("), body.index("def t6a_build_power_graph("))


class ComparisonRunCellTest(unittest.TestCase):
    """The 6a.2.4-run cell counts coverage over the registered (fold_id, h, origin) set, per period."""

    MISSED_FOLD = 5                                       # a validation fold one model never forecast at h = 1

    def run_comparison_cell(self, test_period=True):
        import numpy as np

        from abacus_core.benchmarks.harness import (
            comparison_table,
            coverage_table,
            describe_missing,
            headline_table,
            split_validation_test,
        )

        folds = h2_folds(3)
        targets = {}
        for h in (1, 3, 6, 12):
            values = np.linspace(1.0, 2.0, len(H2_MONTHS))
            values[-h:] = np.nan                         # the last h labels are not realised yet
            targets[h] = pd.DataFrame({"origin": H2_MONTHS, "target_value": values})
        models = ("matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression", "sarima", "xgboost_full_pool")
        frames = {}
        for offset, model_id in enumerate(models):
            rows = [
                {"fold_id": fold.fold_id, "h": h, "origin": fold.month_ends[p],
                 "target_value": targets[h]["target_value"].iloc[p], "forecast": 1.0 + 0.01 * offset}
                for h, fold_list in folds.items() for fold in fold_list for p in fold.test_positions
                if not (model_id == "xgboost_full_pool" and h == 1 and fold.fold_id == self.MISSED_FOLD)
            ]
            frames[model_id] = pd.DataFrame(rows).astype({"fold_id": int, "h": int})
        namespace = {
            "pd": pd, "np": np, "HORIZONS": (1, 3, 6, 12), "t312_folds": folds, "T6A_TEST_PERIOD": test_period,
            "t312_trim": {h: scoreable_validation_origins(f, h) for h, f in folds.items()},
            "cpi_pi_target_frames": targets, "t6a24_frames": frames,
            "mase_denominators": pd.DataFrame(
                [{"fold_id": fold.fold_id, "horizon_m": h, "mase_denominator": 1.0}
                 for h, fold_list in folds.items() for fold in fold_list]),
            "comparison_table": comparison_table, "coverage_table": coverage_table,
            "describe_missing": describe_missing, "headline_table": headline_table,
            "split_validation_test": split_validation_test,
        }
        return run_cell("ed8081e9", {}, namespace)

    def test_coverage_counts_the_registered_set_of_each_period(self):
        namespace = self.run_comparison_cell()
        folds, trim, targets = namespace["t312_folds"], namespace["t312_trim"], namespace["cpi_pi_target_frames"]
        for h in (1, 3, 6, 12):
            realised = set(targets[h].loc[targets[h]["target_value"].notna(), "origin"])
            test_origins = [fold.month_ends[p] for fold in folds[h] for p in fold.test_positions
                            if fold.month_ends[p] > pd.Timestamp("2009-12-31")]
            expected = {"validation": len(trim[h].positions),
                        "test": sum(origin in realised for origin in test_origins)}
            self.assertLess(expected["test"], len(test_origins))      # an unrealised label is not required
            for period, required in expected.items():
                for table in ("coverage", "headline"):
                    with self.subTest(h=h, period=period, table=table):
                        frame = namespace[f"t6a24_{period}_{table}"]
                        self.assertEqual(set(frame.loc[frame["h"] == h, "n_required"]), {required})
        coverage = namespace["t6a24_validation_coverage"].set_index(["model_id", "h"])
        self.assertEqual(coverage.loc[("xgboost_full_pool", 1), "missing_folds"], str(self.MISSED_FOLD))
        self.assertEqual(coverage.loc[("matched_rw", 1), "n_missing"], 0)

    def test_without_the_test_authority_only_validation_is_scored(self):
        namespace = self.run_comparison_cell(test_period=False)
        self.assertEqual(set(namespace["t6a24_validation_headline"]["h"]), {1, 3, 6, 12})
        for table in ("table", "common", "missing", "headline", "coverage"):
            with self.subTest(table=table):
                self.assertIsNone(namespace[f"t6a24_test_{table}"])


ROOT_CELL_ID, PERSIST_CELL_ID = "t6a-root", "t6a24-persist"
FAMILY_CELLS = {"44052a88": "BRIDGE_FROZEN", "03d17010": "SARIMA_FROZEN", "c4b90ef3": "XGBOOST_FROZEN"}


def run_cell(cell_id, environment, namespace):
    import os
    from unittest import mock

    with mock.patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cell_source(cell_id), cell_id, "exec"), namespace)
    return namespace


class BenchmarkPersistenceCellsTest(unittest.TestCase):
    """Heera on #202: the six benchmarks' freeze, panels and tables persist under ABACUS_6A_ROOT."""

    def test_each_family_verifies_its_oos_rerun_against_the_freeze_read_back(self):
        for cell_id, name in FAMILY_CELLS.items():
            with self.subTest(cell=cell_id):
                source = cell_source(cell_id)
                persist = source.index(f"{name} = persist_benchmark_freeze(T6A_ROOT, {name})")
                self.assertLess(source.rindex("freeze_selection("), persist)        # after every family's winner is frozen
                self.assertLess(persist, source.index("verify_freeze(\n"))            # before the OOS rerun checks it
                self.assertIn("if T6A_ROOT is not None:", source[:persist])

    def test_the_root_is_claimed_once_before_the_benchmarks(self):
        from unittest import mock

        from abacus_core import run_manifest

        calls = []
        with mock.patch.object(run_manifest, "resolve_code_commit", lambda cwd: calls.append(cwd) or "c" * 40):
            self.assertIsNone(run_cell(ROOT_CELL_ID, {}, {"PROJECT_ROOT": Path("/p")})["T6A_ROOT"])
            self.assertEqual(calls, [])
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory) / "run"
                namespace = run_cell(ROOT_CELL_ID, {"ABACUS_6A_ROOT": str(out)}, {"PROJECT_ROOT": Path("/p")})
                self.assertEqual((namespace["T6A_ROOT"], namespace["T6A_COMMIT"], calls), (out, "c" * 40, [Path("/p")]))
                self.assertTrue(out.is_dir())
                with self.assertRaises(FileExistsError):                           # no resume: a rerun takes a new root
                    run_cell(ROOT_CELL_ID, {"ABACUS_6A_ROOT": str(out)}, {"PROJECT_ROOT": Path("/p")})
        cells = [c.get("id") for c in json.loads(NOTEBOOK.read_text())["cells"]]
        self.assertLess(cells.index(ROOT_CELL_ID), cells.index("44052a88"))          # before the first freeze
        self.assertLess(cells.index("t6a24paired01"), cells.index(PERSIST_CELL_ID))

    def test_the_test_period_needs_a_full_run_and_a_verified_freeze(self):
        from unittest import mock

        from abacus_core.tuning import oos

        def test_period(environment, authority=lambda freeze, expect: calls.append((freeze, expect))):
            with mock.patch.object(oos, "load_authority", authority):
                return run_cell(ROOT_CELL_ID, environment, {"PROJECT_ROOT": Path("/p")})["T6A_TEST_PERIOD"]

        calls = []
        self.assertFalse(test_period({}))                                            # a bundle or validation build
        self.assertFalse(test_period({**FROZEN}))                                    # a freeze alone is not a full run
        self.assertFalse(test_period({"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation", **FROZEN}))
        self.assertEqual(calls, [])
        self.assertTrue(test_period({"ABACUS_6A_FULL": "1", **FROZEN}))
        self.assertEqual(calls, [("freeze.json", "expect.json")])
        for missing in FROZEN:
            with self.subTest(missing=missing), self.assertRaisesRegex(RuntimeError, "verified freeze"):
                test_period({"ABACUS_6A_FULL": "1", **{k: v for k, v in FROZEN.items() if k != missing}})

        def refuse(freeze, expect):
            raise oos.FreezeViolation("stale freeze")

        with self.assertRaisesRegex(oos.FreezeViolation, "stale freeze"):
            test_period({"ABACUS_6A_FULL": "1", **FROZEN}, refuse)

        calls.clear()
        self.assertFalse(test_period({"ABACUS_6A_SENTINEL": "1"}))
        self.assertEqual(calls, [])
        for combo in (
            {"ABACUS_6A_FULL": "1", "ABACUS_6A_SENTINEL": "1", **FROZEN},
            {"ABACUS_6A_FULL": "1", "ABACUS_6A_SENTINEL": "1"},
        ):
            with self.subTest(combo=sorted(combo)), self.assertRaisesRegex(ValueError, "ABACUS_6A_SENTINEL"):
                test_period(combo)
        self.assertEqual(calls, [])

    def test_every_benchmark_refits_its_test_folds_only_with_the_test_authority(self):
        import ast

        for cell_id, prefix in (("44052a88", "T513"), ("03d17010", "T511"), ("c4b90ef3", "T522")):
            with self.subTest(cell=cell_id):
                tree = ast.parse(cell_source(cell_id))
                fits = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                        and f"{prefix}_TEST_FOLDS" in ast.unparse(n.test)]
                self.assertEqual([ast.unparse(n.test) for n in fits],
                                 [f"T6A_TEST_PERIOD and {prefix}_TEST_FOLDS[{prefix.lower()}_h]"])
                gated = fits + [n for n in ast.walk(tree) if isinstance(n, ast.IfExp)
                                and ast.unparse(n.test) == "T6A_TEST_PERIOD"]     # the fold count the cell asserts
                outside = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == f"{prefix}_TEST_FOLDS"
                           and isinstance(n.ctx, ast.Load) and not any(n in ast.walk(g) for g in gated)]
                self.assertEqual(outside, [])                                      # no test fold is read anywhere else

    def persist_namespace(self, root, test_period=True):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import write_benchmark_freeze

        frame = pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "origin": pd.to_datetime(["2010-01-31", "2010-02-28"]),
                              "target_value": [1.5, 2.5], "forecast": [1.4, 2.6]})
        models = ("matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression", "sarima", "xgboost_full_pool")
        if root is not None:
            write_benchmark_freeze(root, [FrozenConfig(family, 6, "C1", "a" * 64, 0.5)
                                          for family in ("bridge", "sarima", "xgboost")])
        table = pd.DataFrame({"model_id": list(models), "mase": [1.0] * 6})
        from abacus_core.benchmarks.tuning import CandidateTraceRow, SelectionResult

        def selections(family, winner):
            return {6: SelectionResult(
                family=family, h=6, selected_candidate_id=winner, pooled_mse=0.5,
                trace=(CandidateTraceRow(winner, True, "", 2, 2, 0.5),
                       CandidateTraceRow("C-LOSER", True, "", 2, 2, 0.9)),
            )}

        return {"pd": pd, "T6A_ROOT": root, "T6A_COMMIT": "c" * 40, "HORIZONS": (6,), "T6A_TEST_PERIOD": test_period,
                "T5_RECORDED": None,
                "BRIDGE_SELECTIONS": selections("bridge", "C1"),
                "SARIMA_SELECTIONS": selections("sarima", "C1"),
                "XGBOOST_SELECTIONS": selections("xgboost", "C1"),
                "t6a24_validation_frames": {m: frame.iloc[:1] for m in models},
                "t6a24_test_frames": {m: frame.iloc[1:] for m in models},
                "t6a24_validation_table": table, "t6a24_test_table": table,
                "t6a24_validation_headline": table, "t6a24_test_headline": table,
                "t6a24_validation_coverage": table, "t6a24_test_coverage": table,
                "t6a24_validation_paired_loss": frame, "t6a24_test_paired_loss": frame,
                "SARIMA_CANDIDATE_VALIDATION_FALLBACKS": {}, "SARIMA_TEST_FALLBACKS": {},
                "mase_denominators": pd.DataFrame({"fold_id": [0, 1], "horizon_m": [6, 6], "mase_denominator": [0.5, 0.9]})}

    def test_a_root_ends_up_with_both_benchmark_panels_and_six_model_ids(self):
        import hashlib

        from abacus_core.model.artefacts import BENCHMARK_FREEZE, read_panel

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_cell(PERSIST_CELL_ID, {}, self.persist_namespace(root))
            digest = hashlib.sha256((root / BENCHMARK_FREEZE).read_bytes()).hexdigest()
            for period, freeze_digest in (("validation", None), ("test", digest)):
                stored = read_panel(root / "panels" / f"benchmarks-{period}", freeze_digest=freeze_digest)
                self.assertEqual(stored.panel["model_id"].nunique(), 6)
                self.assertEqual(stored.manifest["period"], period)
            self.assertEqual({p.name for p in (root / "benchmarks").iterdir()},
                             {"freeze.json", "a14-validation.csv", "a14-test.csv",
                              "a14-headline-validation.csv", "a14-headline-test.csv",
                              "a14-coverage-validation.csv", "a14-coverage-test.csv",
                              "paired-loss-validation.csv", "paired-loss-test.csv",
                              "selection-trace.csv", "sarima-fallbacks.csv"})
            trace = pd.read_csv(root / "benchmarks" / "selection-trace.csv")
            self.assertEqual(list(trace.columns), list(TRACE_COLUMNS))
            self.assertEqual(sorted(trace["family"].unique()), ["bridge", "sarima", "xgboost"])
            self.assertEqual(int(trace["selected"].sum()), 3)       # one per family at h = 6
            self.assertIn("C-LOSER", set(trace["candidate_id"]))    # the loser is recorded
            self.assertEqual(pd.read_csv(root / "benchmarks" / "a14-test.csv")["model_id"].nunique(), 6)

    def test_without_the_test_authority_a_root_holds_validation_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            namespace = self.persist_namespace(root, test_period=False)
            namespace.update({f"t6a24_test_{name}": None
                              for name in ("table", "headline", "coverage", "paired_loss")})
            run_cell(PERSIST_CELL_ID, {}, namespace)
            self.assertEqual({p.name for p in (root / "panels").iterdir()}, {"benchmarks-validation"})
            self.assertEqual({p.name for p in (root / "benchmarks").iterdir()},
                             {"freeze.json", "a14-validation.csv", "a14-headline-validation.csv",
                              "a14-coverage-validation.csv", "paired-loss-validation.csv",
                              "selection-trace.csv", "sarima-fallbacks.csv"})

    def test_the_fallback_rows_come_from_sarima_fallback_frame(self):
        from unittest import mock

        from abacus_core.benchmarks import tuning

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            namespace = self.persist_namespace(root)
            namespace["SARIMA_CANDIDATE_VALIDATION_FALLBACKS"] = {"S2": {(3, 6): True, (4, 1): True}, "S1": {}}
            namespace["SARIMA_TEST_FALLBACKS"] = {6: {(41, 6): True}}
            with mock.patch.object(tuning, "sarima_fallback_frame", wraps=tuning.sarima_fallback_frame) as spy:
                run_cell(PERSIST_CELL_ID, {}, namespace)
            spy.assert_called_once_with(namespace["SARIMA_CANDIDATE_VALIDATION_FALLBACKS"],
                                        namespace["SARIMA_TEST_FALLBACKS"], {6: "C1"})
            rows = pd.read_csv(root / "benchmarks" / "sarima-fallbacks.csv")
            self.assertEqual(rows.values.tolist(), [["validation", 6, "S2", 3], ["test", 6, "C1", 41]])

    def test_an_incomplete_freeze_is_refused_before_any_panel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            namespace = self.persist_namespace(root)
            namespace["HORIZONS"] = (1, 6)                                            # nothing froze h = 1
            with self.assertRaisesRegex(RuntimeError, "freeze"):
                run_cell(PERSIST_CELL_ID, {}, namespace)
            self.assertFalse((root / "panels").exists())

    def test_nothing_is_written_without_a_root(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            run_cell(PERSIST_CELL_ID, {}, self.persist_namespace(None))
            self.assertEqual(list(Path(directory).iterdir()), [])


class InferenceCellTest(unittest.TestCase):
    def test_persisted_bridge_and_sarima_forecasts_keep_their_identity(self):
        from unittest import mock

        origin = pd.Timestamp("2009-01-01")
        required = pd.DataFrame({"fold_id": [0], "h": [6], "origin": [origin]})
        row = required.assign(case="cpi_only", arm="arm1", target_value=10.0)
        model = row.assign(model_id="stgnn", forecast=10.0)
        benchmarks = pd.concat([
            row.assign(model_id=model_id, forecast=forecast)
            for model_id, forecast in {
                "matched_rw": 10.0,
                "atkeson_ohanian": 10.0,
                "seasonal_naive": 10.0,
                "bridge_regression": 12.0,
                "sarima_univariate": 17.0,
                "xgboost_full_pool": 10.0,
            }.items()
        ], ignore_index=True)
        reference = required[["fold_id", "h"]].assign(scale=1.0)
        manifest = {"period": "validation", "freeze_digest": None}
        panels = [SimpleNamespace(panel=panel, mase_reference=reference, manifest=manifest)
                  for panel in (model, benchmarks)]
        namespace = {
            "HORIZONS": (6,),
            "T5_BENCH_ROOT": None,
            "t312_folds": {6: [SimpleNamespace(fold_id=0, test_positions=(0,))]},
            "t312_trim": {6: SimpleNamespace(positions=(0,), origins=(origin,))},
        }
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "abacus_core.model.artefacts.read_panel", side_effect=panels,
        ):
            for panel_name in ("stgnn", "benchmarks-validation"):
                (Path(directory) / "panels" / panel_name).mkdir(parents=True)
            run_cell("t6b21-run", {
                "ABACUS_6B_INFERENCE": "1", "ABACUS_6B_ROOT": directory,
                "ABACUS_6B_PERIOD": "validation", "ABACUS_6B_CASE": "cpi_only", "ABACUS_6B_ARM": "arm1",
            }, namespace)

        medians = {pair.benchmark_id: pair.benchmark_mase_median
                   for pair in namespace["t6b21_reports"][6].pairs}
        self.assertEqual((medians["bridge"], medians["sarima"]), (2.0, 7.0))


PREFLIGHT_CELL_ID, ATTRIBUTION_CELL_ID = "t6a-preflight-run", "t6b-attribution-run"


def run_standalone_cell(cell_id, environment):
    """Execute one cell against a fresh namespace and return what it printed."""
    import os
    from unittest import mock

    with mock.patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(compile(cell_source(cell_id), cell_id, "exec"), {"__name__": "__main__"})
    return printed.getvalue()


class ArmControlCellsTest(unittest.TestCase):
    """Tasks 6a.2.3/6b.2.4: the preflight and attribution cells stay off by default."""

    def test_the_new_cells_carry_their_markers(self):
        for cell_id, marker in ((PREFLIGHT_CELL_ID, "# 6a.PREFLIGHT-run:"),
                                (ATTRIBUTION_CELL_ID, "# 6b.ATTRIBUTION-run:")):
            with self.subTest(cell=cell_id):
                self.assertTrue(cell_source(cell_id).startswith(marker))

    def test_attribution_reads_the_control_rewire_report(self):
        source = cell_source(ATTRIBUTION_CELL_ID)
        self.assertIn('"rewire_report.json"', source)
        self.assertIn("controls.REWIRE_REPORT_SCHEMA", source)
        self.assertNotIn("t6a_preflight_report", source)

    def test_both_cells_are_off_by_default_and_run_nothing(self):
        from unittest import mock

        with mock.patch("abacus_core.tuning.controls.write_arm1_digest", side_effect=AssertionError("ran")), \
                mock.patch("abacus_core.attribution.evaluate_attribution", side_effect=AssertionError("ran")):
            for cell_id in (PREFLIGHT_CELL_ID, ATTRIBUTION_CELL_ID):
                with self.subTest(cell=cell_id):
                    self.assertIn("skipped", run_standalone_cell(cell_id, {}))

    def test_the_preflight_cell_needs_its_explicit_digest_path(self):
        with self.assertRaisesRegex(RuntimeError, "ABACUS_6A_ARM1_DIGEST_OUT"):
            run_standalone_cell(PREFLIGHT_CELL_ID, {"ABACUS_6A_PREFLIGHT": "1"})

    def test_attribution_refuses_output_inside_a_recorded_root(self):
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "abacus_core.tuning.oos.load_authority", side_effect=AssertionError("read the freeze"),
        ):
            root = Path(directory)
            control, first_shard, second_shard = (root / name for name in ("control", "arm1-first", "arm1-second"))
            for recorded in (control, first_shard, second_shard):
                (recorded / "nested").mkdir(parents=True)
            control_alias, shard_alias = root / "control-alias", root / "shard-alias"
            control_alias.symlink_to(control, target_is_directory=True)
            shard_alias.symlink_to(second_shard, target_is_directory=True)
            case_alias = root / "ARM1-SECOND"

            for control_root, output_parent in (
                (control, control_alias / "nested"),
                (control_alias, control / "nested"),
                (control, first_shard),
                (control, second_shard / "nested"),
                (control, shard_alias / "nested"),
                (control, case_alias / "nested"),
            ):
                with self.subTest(control_root=control_root.name, output_parent=output_parent.relative_to(root)):
                    if output_parent.parent == case_alias and not case_alias.exists():
                        continue
                    with self.assertRaisesRegex(RuntimeError, "ABACUS_6B_ATTRIBUTION_OUT must be outside"):
                        run_standalone_cell(ATTRIBUTION_CELL_ID, {
                            "ABACUS_6B_ATTRIBUTION": "1", "ABACUS_6B_ROOT": str(control_root),
                            "ABACUS_6A_ARM1_ROOTS": os.pathsep.join(map(str, (first_shard, second_shard))),
                            "ABACUS_6A_FREEZE": "freeze.json", "ABACUS_6A_EXPECT": "expect.json",
                            "ABACUS_6B_ATTRIBUTION_OUT": str(output_parent / "attribution.json"),
                        })

    def test_attribution_writes_only_to_a_new_sibling_output(self):
        import dataclasses
        from unittest import mock

        from abacus_core import attribution
        from abacus_core.tuning.controls import REWIRE_REPORT_SCHEMA

        freeze_digest = "f" * 64
        report = attribution.AttributionReport(
            period="test", freeze_digest=freeze_digest, cases=(), horizons=(6,),
            headline=attribution.AttributionVariant("headline", (), ()),
            excluding_degenerate=attribution.AttributionVariant("excluding_degenerate", (), ()),
            excluding_low_change=attribution.AttributionVariant("excluding_low_change", (), ()),
            degenerate_keys=(), low_change_keys=(), changed_fractions=((6, 0, 1, 0.5),),
            low_change_threshold=attribution.LOW_CHANGE_THRESHOLD, provenance=(),
        )
        namespace = {
            "t312_nodes": ("cpi",), "SEEDS": (0,), "HORIZONS": (6,), "t6a_test_ids": {6: (0,)},
            "t312_folds": {6: [SimpleNamespace(fold_id=0, test_origins=(pd.Timestamp("2009-01-01"),))]},
        }
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "abacus_core.tuning.oos.load_authority",
            return_value=(SimpleNamespace(freeze_digest=freeze_digest, cells=()), None),
        ), mock.patch(
            "abacus_core.model.artefacts.read_panel",
            return_value=SimpleNamespace(panel=pd.DataFrame(), manifest={}, mase_reference=pd.DataFrame()),
        ), mock.patch("abacus_core.attribution.evaluate_attribution", return_value=report) as evaluate:
            root = Path(directory)
            control, arm1, output_dir = (root / name for name in ("control", "arm1", "reports"))
            control.mkdir()
            output_dir.mkdir()
            arm1_panel = arm1 / "panels" / attribution.ARM_MODEL_IDS["arm1"]
            arm1_panel.mkdir(parents=True)
            (arm1_panel / "stored-panel").write_bytes(b"recorded panel")
            rewire_report = {
                "schema": REWIRE_REPORT_SCHEMA, "freeze_digest": freeze_digest,
                "period": "test", "arms": ["arm4", "arm5"], "node_ids": ["cpi"],
                "keys": [{"arm": "arm4", "horizon": 6, "fold_id": 0, "floor": 1,
                          "degenerate": False, "changed_fraction": 0.5}],
            }
            (control / "rewire_report.json").write_text(json.dumps(rewire_report), encoding="utf-8")
            input_paths = (control, arm1)
            before = {path: path.read_bytes() if path.is_file() else None
                      for recorded in input_paths for path in recorded.rglob("*")}

            output = output_dir / "attribution.json"
            environment = {
                "ABACUS_6B_ATTRIBUTION": "1", "ABACUS_6B_ROOT": str(control),
                "ABACUS_6A_ARM1_ROOTS": str(arm1), "ABACUS_6A_FREEZE": "freeze.json", "ABACUS_6A_EXPECT": "expect.json",
                "ABACUS_6B_ATTRIBUTION_OUT": str(output),
            }
            run_cell(ATTRIBUTION_CELL_ID, environment, dict(namespace))
            expected = json.loads(json.dumps(dataclasses.asdict(report)))
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), expected)
            output.write_bytes(b"existing report")
            with self.assertRaises(FileExistsError):
                run_cell(ATTRIBUTION_CELL_ID, environment, dict(namespace))
            self.assertEqual(output.read_bytes(), b"existing report")

            # Replace the destination pathname while the cell is evaluating attribution.
            moved = root / "moved-reports"
            replacement_output = "after-swap.json"

            def replace_destination(**kwargs):
                output_dir.rename(moved)
                output_dir.symlink_to(control, target_is_directory=True)
                return report

            evaluate.side_effect = replace_destination
            environment["ABACUS_6B_ATTRIBUTION_OUT"] = str(output_dir / replacement_output)
            with self.assertRaisesRegex(RuntimeError, "output directory changed"):
                run_cell(ATTRIBUTION_CELL_ID, environment, dict(namespace))
            self.assertFalse((moved / replacement_output).exists())
            after = {path: path.read_bytes() if path.is_file() else None
                     for recorded in input_paths for path in recorded.rglob("*")}
            self.assertEqual(after, before)

    def test_the_attribution_cell_needs_the_rewire_report(self):
        from types import SimpleNamespace
        from unittest import mock

        with mock.patch(
            "abacus_core.tuning.handoff.resolve_arm1_handoff",
            return_value=SimpleNamespace(roots=(Path("arm1-root"),)),
        ), mock.patch(
            "abacus_core.tuning.oos.load_authority",
            return_value=(SimpleNamespace(freeze_digest="f" * 64), None),
        ), self.assertRaisesRegex(RuntimeError, "no rewire report"):
            run_standalone_cell(ATTRIBUTION_CELL_ID, {
                "ABACUS_6B_ATTRIBUTION": "1", "ABACUS_6A_ROOT": "control-root",
                "ABACUS_6A_ARM1_ROOTS": "arm1-root",
                "ABACUS_6A_FREEZE": "freeze.json", "ABACUS_6A_EXPECT": "expect.json",
                "ABACUS_6B_ATTRIBUTION_OUT": "attribution.json",
            })

    def test_the_attribution_cell_reads_a_recorded_control_root(self):
        # A recorded control run's root cannot be ABACUS_6A_ROOT: the 6a-root cell refuses one that exists.
        from types import SimpleNamespace
        from unittest import mock

        with mock.patch(
            "abacus_core.tuning.handoff.resolve_arm1_handoff",
            return_value=SimpleNamespace(roots=(Path("arm1-root"),)),
        ), mock.patch(
            "abacus_core.tuning.oos.load_authority",
            return_value=(SimpleNamespace(freeze_digest="f" * 64), None),
        ), self.assertRaisesRegex(RuntimeError, "no rewire report at recorded-root"):
            run_standalone_cell(ATTRIBUTION_CELL_ID, {
                "ABACUS_6B_ATTRIBUTION": "1", "ABACUS_6B_ROOT": "recorded-root", "ABACUS_6A_ROOT": "control-root",
                "ABACUS_6A_ARM1_ROOTS": "arm1-root",
                "ABACUS_6A_FREEZE": "freeze.json", "ABACUS_6A_EXPECT": "expect.json",
                "ABACUS_6B_ATTRIBUTION_OUT": "attribution.json",
            })


if __name__ == "__main__":
    unittest.main()
