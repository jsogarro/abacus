"""The notebook only reads and previews the materialized feature CSV."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"

# Notebook loading must never import the materializer or replay source history.
# Pure contract helpers (timing, temporal, experiment_contracts) may be imported
# for the fold audit; acquisition, caching, derivation and materialization
# modules may not. The Phase 4 model subpackage is listed module by module: it
# builds tensors from frames the notebook already holds and reads no file, so
# it cannot acquire, cache, derive or materialize anything. A new module is
# added here by name, never by prefix.
READ_ONLY_CORE = (
    "abacus_core", "abacus_core.timing", "abacus_core.temporal", "abacus_core.experiment_contracts",
    "abacus_core.model", "abacus_core.model.dataset", "abacus_core.model.edges",
    "abacus_core.model.invariants", "abacus_core.model.tcn", "abacus_core.model.tensors",
)
IMPORT_GUARD = r'''
import builtins
READ_ONLY_CORE_MODULES = set(%r)
''' % (READ_ONLY_CORE,) + r'''
original_import = builtins.__import__
def read_only_import(name, *args, **kwargs):
    if name.startswith("abacus_core") and name not in READ_ONLY_CORE_MODULES:
        raise AssertionError("The notebook must only read its materialized CSV")
    return original_import(name, *args, **kwargs)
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
        self.assertEqual(script.read_text(), exported)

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

    def test_no_cell_imports_beyond_the_read_only_core(self):
        # The import guard only sees the cells this suite executes. This reads
        # every cell instead, so a forbidden import in a later cell fails here
        # rather than waiting for the full execution in tests/heavy.
        import ast
        import json

        allowed = set(READ_ONLY_CORE)
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        imported = set()
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    imported.add(node.module)
                    imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        core = {name for name in imported if name == "abacus_core" or name.startswith("abacus_core.")}
        # `from abacus_core.timing import X` records abacus_core.timing.X; only
        # the module part decides whether the import is allowed.
        forbidden = sorted(name for name in core
                           if name not in allowed and name.rsplit(".", 1)[0] not in allowed)
        self.assertEqual(forbidden, [])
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


if __name__ == "__main__":
    unittest.main()
