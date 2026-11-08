from __future__ import annotations

import importlib.util
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/vast/execute_notebook.py"
SPEC = importlib.util.spec_from_file_location("vast_execute_notebook", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

try:
    import nbformat
    import nbclient  # noqa: F401  # the project image has both; the bare host may not
except ImportError:  # pragma: no cover
    nbformat = None


@unittest.skipIf(nbformat is None, "needs nbclient and a python3 kernel (run in the project image)")
class ExecuteNotebookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dir = Path(self.temporary.name)

    def _run(self, *sources: str) -> tuple[int, dict, str]:
        source = self.dir / "in.ipynb"
        nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(s) for s in sources]), source)
        output, log = self.dir / "out" / "in.ipynb", self.dir / "out" / "notebook.log"
        output.parent.mkdir()
        code = MODULE.execute(source, output, log)
        return code, nbformat.read(output, as_version=4), log.read_text(encoding="utf-8")

    def test_failed_run_still_saves_the_executed_notebook_and_logs_the_error(self) -> None:
        code, saved, log = self._run("print('setup done')", "raise RuntimeError('boom in cell 2')", "print('never')")
        self.assertNotEqual(code, 0)
        self.assertEqual(saved.cells[0].outputs[0]["text"], "setup done\n")
        self.assertEqual(saved.cells[1].outputs[0]["ename"], "RuntimeError")
        self.assertEqual(saved.cells[2].get("outputs"), [])
        self.assertIn("cell 2/3 FAILED", log)
        self.assertIn("boom in cell 2", log)
        self.assertNotIn("cell 3/3 start", log)

    def test_each_cell_is_logged_with_its_duration_and_timing_is_kept(self) -> None:
        code, saved, log = self._run("x = 1", "import time; time.sleep(0.2)")
        self.assertEqual(code, 0)
        self.assertIn("cell 1/2 start", log)
        self.assertRegex(log, r"cell 2/2 ok [0-9.]+ s")
        self.assertIn("shell.execute_reply", saved.cells[1].metadata["execution"])  # per-cell end time for ranking

    def test_markdown_cells_are_skipped_and_code_cells_numbered_among_themselves(self) -> None:
        source = self.dir / "mixed.ipynb"
        cells = [nbformat.v4.new_markdown_cell("# intro"), nbformat.v4.new_code_cell("x = 1"),
                 nbformat.v4.new_markdown_cell("text"), nbformat.v4.new_code_cell("y = x + 1")]
        nbformat.write(nbformat.v4.new_notebook(cells=cells), source)
        output, log = self.dir / "out" / "mixed.ipynb", self.dir / "out" / "notebook.log"
        output.parent.mkdir()
        self.assertEqual(MODULE.execute(source, output, log), 0)
        text = log.read_text(encoding="utf-8")
        self.assertRegex(text, r"cell 1/2 ok [0-9.]+ s")
        self.assertRegex(text, r"cell 2/2 ok [0-9.]+ s")

    def test_notebook_is_saved_after_every_cell(self) -> None:
        output = self.dir / "out" / "in.ipynb"
        code, _, _ = self._run(f"import pathlib; assert not pathlib.Path({str(output)!r}).exists()",
                               f"import pathlib, json; assert json.loads(pathlib.Path({str(output)!r}).read_text())['cells'][0]['execution_count'] == 1")
        self.assertEqual(code, 0)


    def test_kernel_death_still_saves_and_logs(self) -> None:
        code, saved, log = self._run("import os; os._exit(1)")
        self.assertNotEqual(code, 0)
        self.assertEqual(len(saved.cells), 1)
        self.assertIn("run stopped", log)

    def test_kernel_starts_in_the_notebook_directory_like_nbconvert(self) -> None:
        code, saved, _ = self._run("import os; print(os.getcwd())")
        self.assertEqual(code, 0)
        self.assertEqual(saved.cells[0].outputs[0]["text"].strip(), str(self.dir.resolve()))

    def test_empty_code_cells_are_logged_as_skipped_not_started(self) -> None:
        code, _, log = self._run("", "   \n", "y = 1")
        self.assertEqual(code, 0)
        self.assertIn("cell 1/3 skipped", log)
        self.assertIn("cell 2/3 skipped", log)
        self.assertNotIn("cell 1/3 start", log)
        self.assertRegex(log, r"cell 3/3 ok [0-9.]+ s")

    def test_cells_tagged_skip_execution_are_logged_as_skipped(self) -> None:
        source = self.dir / "tagged.ipynb"
        tagged = nbformat.v4.new_code_cell("raise RuntimeError('never runs')")
        tagged.metadata["tags"] = ["skip-execution"]
        nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1"), tagged]), source)
        output, log = self.dir / "out" / "tagged.ipynb", self.dir / "out" / "notebook.log"
        output.parent.mkdir()
        self.assertEqual(MODULE.execute(source, output, log), 0)
        self.assertIn("cell 2/2 skipped", log.read_text(encoding="utf-8"))

    def test_kernel_death_names_the_cell_it_died_in(self) -> None:
        code, saved, log = self._run("x = 1", "import os; os._exit(3)")
        self.assertNotEqual(code, 0)
        self.assertIn("run stopped inside cell 2/2", log)
        self.assertNotIn("outside a cell", log)
        self.assertEqual(saved.cells[0].outputs, [])
        self.assertEqual(saved.cells[0].execution_count, 1)  # the finished cell is kept

    def test_a_failure_before_any_cell_still_says_outside_a_cell(self) -> None:
        source = self.dir / "in.ipynb"
        nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1")]), source)
        output, log = self.dir / "out" / "in.ipynb", self.dir / "out" / "notebook.log"
        output.parent.mkdir()
        with mock.patch("nbclient.NotebookClient.execute", side_effect=RuntimeError("no kernel")):
            self.assertEqual(MODULE.execute(source, output, log), 1)
        self.assertIn("run stopped outside a cell", log.read_text(encoding="utf-8"))

    def test_sigterm_from_docker_stop_saves_the_notebook_as_far_as_it_got(self) -> None:
        source = self.dir / "slow.ipynb"
        marker = self.dir / "partial.flag"
        cells = [
            nbformat.v4.new_code_cell("print('first done')"),
            # Output of the cell still running when SIGTERM arrives exists only in memory, so only the
            # handler's own save() can put it in the notebook.
            nbformat.v4.new_code_cell(
                f"import pathlib, time\nprint('partial', flush=True)\ntime.sleep(2)\n"
                f"pathlib.Path({str(marker)!r}).touch()\ntime.sleep(120)"),
        ]
        nbformat.write(nbformat.v4.new_notebook(cells=cells), source)
        output, log = self.dir / "out" / "slow.ipynb", self.dir / "out" / "notebook.log"
        output.parent.mkdir()
        runner = subprocess.Popen(
            [sys.executable, str(SCRIPT), str(source), str(output), str(log)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(runner.kill)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.2)
        self.assertTrue(marker.exists())
        time.sleep(1)  # let nbclient record the partial output it was sent
        runner.send_signal(signal.SIGTERM)
        self.assertEqual(runner.wait(timeout=60), 128 + signal.SIGTERM)
        saved = nbformat.read(output, as_version=4)
        self.assertEqual(saved.cells[0].outputs[0]["text"], "first done\n")
        self.assertEqual(saved.cells[1].outputs[0]["text"], "partial\n")
        self.assertIn("SIGTERM", log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
