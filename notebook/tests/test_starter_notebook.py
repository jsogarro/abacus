"""The data-loading starter runs without the old delivery bootstrap globals."""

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
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Snapshot:", result.stdout)
        self.assertIn("CPIAUCSL", result.stdout)

    def test_fresh_kernel_from_project_and_notebook_directories(self):
        code = r'''
import csv
import json
import sys
from pathlib import Path

document = json.loads(Path(sys.argv[1]).read_text())
assert len(document["cells"]) == 4
namespace = {"__name__": "__main__", "display": lambda value: None}
for cell in document["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<starter cell>", "exec"), namespace)
with namespace["observations_path"].open(newline="") as stream:
    reader = csv.DictReader(stream)
    columns = reader.fieldnames
    rows = list(reader)
assert rows, "Published snapshot must contain observations"
assert len(namespace["observations"]) == len(rows)
assert list(namespace["observations"].columns) == columns
'''
        for directory in (ROOT, ROOT / "notebook"):
            with self.subTest(directory=directory):
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", code, str(NOTEBOOK)],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
