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
# modules may not.
IMPORT_GUARD = r'''
import builtins
READ_ONLY_CORE_MODULES = {
    "abacus_core", "abacus_core.timing", "abacus_core.temporal", "abacus_core.experiment_contracts",
}
original_import = builtins.__import__
def read_only_import(name, *args, **kwargs):
    if name.startswith("abacus_core") and name not in READ_ONLY_CORE_MODULES:
        raise AssertionError("The notebook must only read its materialized CSV")
    return original_import(name, *args, **kwargs)
builtins.__import__ = read_only_import
'''

# The notebook is executed end to end exactly once per suite run, by
# test_python_export_matches_and_runs_outside_checkout, with the import guard
# active for every cell. Since the Phase 3 cells landed, one execution takes
# many minutes, and three of them made this file most of the required check.
RUN_EXPORT = IMPORT_GUARD + r'''
import runpy
import sys
runpy.run_path(sys.argv[1], run_name="__main__")
'''


class StarterNotebookTest(unittest.TestCase):
    def test_python_export_matches_and_runs_outside_checkout(self):
        import nbformat
        from nbconvert import PythonExporter

        script = NOTEBOOK.with_suffix(".py")
        exported, _ = PythonExporter().from_notebook_node(
            nbformat.read(NOTEBOOK, as_version=4)
        )
        self.assertEqual(script.read_text(), exported)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", RUN_EXPORT, str(script)],
                cwd=directory,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Rows: 432", result.stdout)
        self.assertIn("Columns: 464", result.stdout)
        self.assertIn("Source level channels: 33", result.stdout)
        self.assertIn("master_features_source-preview-v5-monthly-native-level-v1.csv", result.stdout)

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
