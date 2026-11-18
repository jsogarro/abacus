from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vast_watch_run_git", ROOT / "scripts/vast/watch_run.py")
assert spec is not None and spec.loader is not None
watch = importlib.util.module_from_spec(spec)
sys.modules["vast_watch_run_git"] = watch
spec.loader.exec_module(watch)

# Stand-in for `claude -p`: FAKE_CLAUDE_MODE picks what the fix session does.
FAKE_CLAUDE = """#!/bin/bash
case "$FAKE_CLAUDE_MODE" in
  push)     echo fix > fix.txt && git add fix.txt && git commit -qm fix && git push -q -u origin HEAD ;;
  unpushed) echo fix > fix.txt && git add fix.txt && git commit -qm fix ;;
  nothing)  : ;;
  bare)     git push -q -u origin HEAD ;;
esac
"""

IDENTITY = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, **IDENTITY}).stdout.strip()


class DefaultFixerGitTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        origin = self.tmp / "origin.git"
        git("init", "-q", "--bare", str(origin), cwd=self.tmp)
        self.repo = self.tmp / "abacus"
        git("clone", "-q", str(origin), str(self.repo), cwd=self.tmp)
        (self.repo / "a.txt").write_text("a\n", encoding="utf-8")
        git("add", "a.txt", cwd=self.repo)
        git("commit", "-qm", "base", cwd=self.repo)
        git("push", "-q", "origin", "HEAD", cwd=self.repo)
        self.sha = git("rev-parse", "HEAD", cwd=self.repo)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "claude").write_text(FAKE_CLAUDE, encoding="utf-8")
        (bin_dir / "claude").chmod(0o755)
        self.outputs = self.tmp / "vast-outputs" / "run-1"
        self.outputs.mkdir(parents=True)
        self.path = f"{bin_dir}:{os.environ['PATH']}"

    def fix(self, mode: str) -> str | None:
        env = {"PATH": self.path, "FAKE_CLAUDE_MODE": mode, **IDENTITY}
        with mock.patch.object(watch, "REPO_ROOT", self.repo), mock.patch.dict(os.environ, env):
            return watch.default_fixer("run-1", 1, self.sha, self.outputs, "Traceback ...", "sonnet")

    def test_pushed_fix_on_the_autofix_branch_is_returned(self) -> None:
        head = self.fix("push")
        tree = self.tmp / "abacus-autofix-run-1-1"
        self.assertEqual(head, git("rev-parse", "HEAD", cwd=tree))
        self.assertNotEqual(head, self.sha)
        self.assertEqual(git("branch", "--show-current", cwd=tree), "autofix/run-1-1")
        self.assertTrue((self.outputs.parent / "run-1-autofix1.claude.log").is_file())

    def test_unpushed_fix_is_refused(self) -> None:
        self.assertIsNone(self.fix("unpushed"))

    def test_no_commit_is_refused(self) -> None:
        self.assertIsNone(self.fix("nothing"))

    def test_pushed_branch_without_a_new_commit_is_refused(self) -> None:
        self.assertIsNone(self.fix("bare"))

    def test_existing_autofix_branch_is_refused(self) -> None:
        git("branch", "autofix/run-1-1", cwd=self.repo)
        self.assertIsNone(self.fix("push"))


if __name__ == "__main__":
    unittest.main()
