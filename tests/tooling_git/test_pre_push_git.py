"""``pre_push_check.check()`` against real scratch repositories. Needs git, so CI
runs this directory on the runner host, not in the project image (which has none)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from scripts import pre_push_check

# Keep the developer's own git config (signing, hooks, default branch) out of the scratch repos.
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}
MODULE = "src/abacus_core/model/x.py"  # a subpackage, so the manifest rule stays out of it


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, GIT_ENV)
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "--quiet", "--initial-branch=main")
        self.commit({
            MODULE: "def used(): pass\n",
            "notebook/Abacus_Unified_STGNN_FINAL.py": "from abacus_core.model.x import used\nused()\n",
            "docs/module-reference.md": "## src/abacus_core/model/x.py\n\n`used`\n",
            "README.md": "base\n",
        })
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("switch", "--quiet", "-c", "feature")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, files: dict[str, str]) -> str:
        for path, text in files.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(text, encoding="utf-8")
        self.git("add", "--all")
        self.git("commit", "--quiet", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def check(self, commit: str) -> tuple[list[str], list[str]]:
        return pre_push_check.check(self.root, commit)

    def test_reviewed_documented_change_passes(self) -> None:
        commit = self.commit({MODULE: "def used(): pass\n\ndef helper(): pass\n",
                              "docs/module-reference.md": "## src/abacus_core/model/x.py\n\n`used`, `helper`\n",
                              "tests/test_x.py": "helper\n"})
        mark = pre_push_check.review_mark(self.root, commit)
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        self.assertEqual(self.check(commit), ([], []))

    def test_unused_helper_warns_but_undocumented_unreviewed_code_blocks(self) -> None:
        problems, warnings = self.check(self.commit({MODULE: "def used(): pass\n\ndef orphan(): pass\n"}))
        self.assertEqual(warnings, [f"New {MODULE}:orphan is named nowhere else -> finding-dead-code"])
        for skill in ("documenting-code", "reviewing-code"):
            self.assertTrue(any(skill in p for p in problems), (skill, problems))
        self.assertFalse(any("finding-dead-code" in p for p in problems), problems)

    def test_wholly_unused_new_module_blocks(self) -> None:
        problems, _ = self.check(self.commit({"src/abacus_core/model/y.py": "def a(): pass\n\ndef b(): pass\n"}))
        self.assertIn("New module src/abacus_core/model/y.py: nothing names any of its definitions -> finding-dead-code", problems)

    def test_conflict_with_main_warns_without_blocking(self) -> None:
        commit = self.commit({"README.md": "branch\n"})
        self.git("switch", "--quiet", "main")
        self.git("update-ref", "refs/remotes/origin/main", self.commit({"README.md": "main\n"}))
        problems, warnings = self.check(commit)
        self.assertEqual(problems, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("resolving-merge-conflicts", warnings[0])

    def test_judges_the_commit_not_the_working_tree(self) -> None:
        commit = self.commit({"README.md": "docs only\n"})
        (self.root / MODULE).write_text("def used(): pass\n\ndef uncommitted_orphan(): pass\n", encoding="utf-8")
        self.assertEqual(self.check(commit), ([], []))


if __name__ == "__main__":
    unittest.main()
