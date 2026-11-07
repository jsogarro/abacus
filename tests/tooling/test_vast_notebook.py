from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/vast/serve_notebook.py"
SPEC = importlib.util.spec_from_file_location("vast_notebook", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class VastNotebookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sha = "a" * 40
        release = self.root / "releases" / self.sha
        release.mkdir(parents=True)
        (release / ".abacus-source-sha").write_text(self.sha + "\n", encoding="utf-8")
        (self.root / "shared").mkdir()
        (self.root / "shared" / "current").symlink_to(release, target_is_directory=True)
        (self.root / "outputs").mkdir()
        (self.root / "provenance").mkdir()
        self.image_id = "sha256:" + "b" * 64
        (self.root / "provenance" / "runtime-test.json").write_text(json.dumps({
            "source_sha": self.sha,
            "runtime_image": "abacus-gpu:test",
            "runtime_image_id": self.image_id,
        }), encoding="utf-8")

    def test_uses_pinned_gpu_image_and_localhost_only_port(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            command = MODULE.docker_command(self.root, 8888)
        self.assertIn("127.0.0.1:8888:8888", command)
        self.assertIn("--gpus", command)
        self.assertIn("all", command)
        self.assertIn(f"type=bind,source={(self.root / 'releases' / self.sha).resolve()},target=/work,readonly", command)
        self.assertIn(f"type=bind,source={self.root / 'outputs'},target=/outputs", command)
        self.assertIn("abacus-gpu:test", command)

    def test_rejects_image_provenance_mismatch(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "sha256:wrong\n", "")):
            with self.assertRaisesRegex(MODULE.NotebookError, "does not match"):
                MODULE.docker_command(self.root, 8888)

    def test_rejects_ambiguous_runtime(self) -> None:
        (self.root / "provenance" / "runtime-other.json").write_text(json.dumps({
            "source_sha": self.sha,
            "runtime_image": "abacus-gpu:other",
            "runtime_image_id": "sha256:" + "c" * 64,
        }), encoding="utf-8")
        with self.assertRaisesRegex(MODULE.NotebookError, "exactly one"):
            MODULE.runtime_for(self.root)


if __name__ == "__main__":
    unittest.main()
