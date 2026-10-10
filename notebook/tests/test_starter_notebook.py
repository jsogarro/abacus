"""The notebook only reads and previews the materialized feature CSV."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"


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
                [sys.executable, "-I", "-B", str(script)],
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
        code = r'''
import builtins
import json
import sys
from pathlib import Path
import pandas as pd

# Notebook loading must never import the materializer or replay source history.
# Pure contract helpers (timing, temporal, experiment_contracts) may be imported
# for the fold audit; acquisition, caching, derivation and materialization
# modules may not. The Phase 4 model subpackage is listed module by module: it
# builds tensors from frames the notebook already holds and reads no file, so
# it cannot acquire, cache, derive or materialize anything.
READ_ONLY_CORE_MODULES = {
    "abacus_core", "abacus_core.timing", "abacus_core.temporal", "abacus_core.experiment_contracts",
    "abacus_core.model", "abacus_core.model.dataset", "abacus_core.model.edges",
    "abacus_core.model.invariants", "abacus_core.model.tcn", "abacus_core.model.tensors",
}
original_import = builtins.__import__
def read_only_import(name, *args, **kwargs):
    if name.startswith("abacus_core") and name not in READ_ONLY_CORE_MODULES:
        raise AssertionError("The notebook must only read its materialized CSV")
    return original_import(name, *args, **kwargs)
builtins.__import__ = read_only_import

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
namespace = {"__name__": "__main__", "display": lambda value: None}
for cell in cells:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<starter cell>", "exec"), namespace)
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
