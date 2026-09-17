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
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Rows: 420", result.stdout)
        self.assertIn("Columns: 76", result.stdout)
        self.assertIn("master_features_model-v1-monthly-provisional-v1.csv", result.stdout)

    def test_loader_from_project_and_notebook_directories_matches_csv(self):
        code = r'''
import builtins
import json
import sys
from pathlib import Path
import pandas as pd

# Notebook loading must never import the materializer or replay source history.
original_import = builtins.__import__
def read_only_import(name, *args, **kwargs):
    if name == "abacus_core" or name.startswith("abacus_core."):
        raise AssertionError("The notebook must only read its materialized CSV")
    return original_import(name, *args, **kwargs)
builtins.__import__ = read_only_import

document = json.loads(Path(sys.argv[1]).read_text())
assert len(document["cells"]) == 6
assert sum(cell["cell_type"] == "code" for cell in document["cells"]) == 5
assert "".join(document["cells"][-2]["source"]).strip() == "master_features_df.head()"
assert "".join(document["cells"][-1]["source"]).strip() == "master_features_df.tail()"
namespace = {"__name__": "__main__", "display": lambda value: None}
for cell in document["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<starter cell>", "exec"), namespace)
features = namespace["master_features_df"]
pd.testing.assert_frame_equal(features, pd.read_csv(namespace["features_path"], float_precision="round_trip"))
assert features.shape == (420, 76)
assert features.head().iloc[0]["origin"] == "1990-01-31"
assert features.tail().iloc[-1]["origin"] == "2024-12-31"
'''
        for directory in (ROOT, ROOT / "notebook"):
            with self.subTest(directory=directory):
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", code, str(NOTEBOOK)],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
