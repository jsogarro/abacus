"""``.github/scripts/gate-scope.sh`` against a real scratch repository. Needs git, so CI
runs this directory on the runner host, not in the project image (which has none)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT / ".github/scripts/gate-scope.sh"
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}


class HeavyScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "--quiet", "--initial-branch=main")
        self.base = self.commit("notebook/Abacus_Unified_STGNN_FINAL.py", "base\n")
        self.head = self.commit("notebook/Abacus_Unified_STGNN_FINAL.py", "changed\n")   # a heavy input

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True, text=True,
                              env={**os.environ, **GIT_ENV}).stdout.strip()

    def commit(self, path: str, text: str) -> str:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(text, encoding="utf-8")
        self.git("add", "--all")
        self.git("commit", "--quiet", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def scope(self, event: str, **env: str) -> dict[str, str]:
        out = subprocess.run(
            ["bash", str(SCRIPT)], cwd=self.root, check=True, capture_output=True, text=True,
            env={"PATH": os.environ["PATH"], **GIT_ENV, "GITHUB_EVENT_NAME": event, "GITHUB_JOB": "shared-tests",
                 "PR_BASE_SHA": self.base, "PR_HEAD_SHA": self.head, **env}).stdout
        return dict(line.split("=", 1) for line in out.split())

    def test_a_pull_request_runs_the_fast_tier_only(self) -> None:
        self.assertEqual(self.scope("pull_request")["run"], "true")
        self.assertEqual(self.scope("pull_request")["heavy"], "false")

    def test_the_run_heavy_label_opts_a_pull_request_in(self) -> None:
        self.assertEqual(self.scope("pull_request", PR_LABELS="docs,run-heavy")["heavy"], "true")
        self.assertEqual(self.scope("pull_request", PR_LABELS="run-heavy-later")["heavy"], "false")

    def test_the_label_does_not_run_heavy_when_no_heavy_input_changed(self) -> None:
        self.head = self.commit("docs/x.md", "doc\n")
        self.base = self.git("rev-parse", "HEAD~1")
        self.assertEqual(self.scope("pull_request", PR_LABELS="run-heavy")["heavy"], "false")

    def test_nightly_and_manual_runs_still_run_heavy(self) -> None:
        for event in ("schedule", "workflow_dispatch", "merge_group"):
            with self.subTest(event=event):
                self.assertEqual(self.scope(event)["heavy"], "true")


if __name__ == "__main__":
    unittest.main()
