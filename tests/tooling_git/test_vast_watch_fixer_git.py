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

# Stand-in for `claude -p`: records its arguments and environment, then FAKE_CLAUDE_MODE picks what
# the fix session does. The watcher, not the session, pushes the branch.
FAKE_CLAUDE = """#!/bin/bash
printf '%s\\n' "$@" > "$FAKE_CLAUDE_RECORD.args"
env > "$FAKE_CLAUDE_RECORD.env"
case "$FAKE_CLAUDE_MODE" in
  commit)  echo fix > fix.txt && git add fix.txt && git commit -qm fix ;;
  nothing) : ;;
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
        self.record = self.tmp / "claude"
        env = {"PATH": self.path, "FAKE_CLAUDE_MODE": mode, "FAKE_CLAUDE_RECORD": str(self.record),
               "VAST_API_KEY": "secret", "VASTAI_BIN": "/x/vastai", "SSH_AUTH_SOCK": "/tmp/agent", **IDENTITY}
        with mock.patch.object(watch, "REPO_ROOT", self.repo), mock.patch.dict(os.environ, env):
            return watch.default_fixer("run-1", 1, self.sha, self.outputs, "Traceback ...", "sonnet")

    def test_fix_commit_is_pushed_by_the_watcher_and_returned(self) -> None:
        head = self.fix("commit")
        tree = self.tmp / "abacus-autofix-run-1-1"
        self.assertEqual(head, git("rev-parse", "HEAD", cwd=tree))
        self.assertNotEqual(head, self.sha)
        self.assertEqual(git("branch", "--show-current", cwd=tree), "autofix/run-1-1")
        self.assertEqual(git("rev-parse", "refs/heads/autofix/run-1-1", cwd=self.tmp / "origin.git"), head)
        self.assertTrue((self.outputs.parent / "run-1-autofix1.claude.log").is_file())

    def test_session_cannot_reach_the_box_or_push(self) -> None:
        self.fix("nothing")
        args = (self.record.with_suffix(".args")).read_text(encoding="utf-8").splitlines()
        denied = args[args.index("--disallowedTools") + 1]
        for rule in ("Bash(git push:*)", "Bash(ssh:*)", "Bash(scp:*)", "Bash(vastai:*)"):
            self.assertIn(rule, denied)
        env = (self.record.with_suffix(".env")).read_text(encoding="utf-8")
        for name in ("VAST_API_KEY=", "VASTAI_BIN=", "SSH_AUTH_SOCK="):
            self.assertNotIn(name, env)

    def test_no_commit_is_refused(self) -> None:
        self.assertIsNone(self.fix("nothing"))
        self.assertEqual(git("ls-remote", "origin", "refs/heads/autofix/run-1-1", cwd=self.repo), "")

    def test_push_rejected_by_the_pre_push_hook_is_refused(self) -> None:
        hook = self.repo / ".git" / "hooks" / "pre-push"
        hook.write_text("#!/bin/sh\necho not reviewed >&2\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)
        self.assertIsNone(self.fix("commit"))

    def test_existing_autofix_branch_is_refused(self) -> None:
        git("branch", "autofix/run-1-1", cwd=self.repo)
        self.assertIsNone(self.fix("commit"))


if __name__ == "__main__":
    unittest.main()
