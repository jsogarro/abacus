"""``.github/scripts/gate-scope.sh`` against a real scratch repository. Needs git, so CI
runs this directory on the runner host, not in the project image (which has none)."""

from __future__ import annotations

from collections.abc import Sequence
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


RECORDED_BENCHMARK_PATHS = (
    "verification/6a-arm1-oos/root/benchmarks/freeze.json",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel.csv",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel_manifest.json",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/mase_reference.csv",
    "verification/6a-arm1-oos/root/panels/benchmarks-test/panel.csv",
    "verification/6a-arm1-oos/root/panels/benchmarks-test/panel_manifest.json",
    "verification/6a-arm1-oos/root/panels/benchmarks-test/mase_reference.csv",
)
RECORDED_STGNN_PANEL_PATHS = (
    "verification/6a-arm1-oos/root/panels/stgnn/panel.csv",
    "verification/6a-arm1-oos/root/panels/stgnn/panel_manifest.json",
    "verification/6a-arm1-oos/root/panels/stgnn/mase_reference.csv",
)
RECORDED_TUNING_FREEZE_PATH = "verification/6a-freeze/freeze.json"
PREREGISTRATION_DOC_PATH = "docs/preregistration.md"
PREREGISTRATION_LEDGER_PATH = "docs/preregistration.FROZEN.md"
PREREGISTRATION_PATHS = (
    (PREREGISTRATION_DOC_PATH, "true"),
    (PREREGISTRATION_LEDGER_PATH, "false"),
)
UNREAD_DOC_PATHS = (
    "docs/notes.md",
    "docs/architecture.md",
    "docs/preregistration_md",
    "docs/preregistration.md.bak",
    "docs/preregistration.FROZEN_md",
    "docs/preregistration.FROZEN.md.bak",
    "docs/preregistration.DRAFT.md",
    "docs/sub/preregistration.md",
    "docs/sub/preregistration.FROZEN.md",
)
UNREAD_VERIFICATION_PATHS = (
    "verification/v1-alfred-vintages/report.md",
    "verification/6a-freeze/README.md",
    "verification/6a-freeze/inputs/expect.json",
    "verification/6a-freeze/benchmarks/freeze.json",
    "verification/6a-freeze/freeze_json",
    "verification/6a-freeze/freeze.json.bak",
    "verification/other/verification/6a-freeze/freeze.json",
    "verification/6a-arm1-oos/root/timing.json",
    "verification/6a-arm1-oos/root/benchmarks/a14-validation.csv",
    "verification/6a-arm1-oos/root/benchmarks/freeze_json",
    "verification/6a-arm1-oos/root/panels/stgnn/panel.csv.bak",
    "verification/6a-arm1-oos/root/panels/stgnn/panel_csv",
    "verification/6a-arm1-oos/root/panels/stgnn/panel_manifest_json",
    "verification/6a-arm1-oos/root/panels/stgnn/mase_reference_csv",
    "verification/6a-arm1-oos/root/panels/stgnn/README.md",
    "verification/6a-arm1-oos/root/panels/stgnn-arm4/panel.csv",
    "verification/other/verification/6a-arm1-oos/root/panels/stgnn/panel.csv",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel.csv.bak",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel_csv",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel_manifest_json",
    "verification/6a-arm1-oos/root/panels/benchmarks-validation/mase_reference_csv",
)
BULK_VERIFICATION_PATHS = tuple(f"verification/z-bulk/file-{i:04d}.txt" for i in range(5000))
BULK_DOC_PATHS = tuple(f"docs/z-bulk/doc-{i:04d}.md" for i in range(5000))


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

    def commit_paths(self, paths: Sequence[str], *, parent: str | None = None) -> str:
        parent_sha = parent or self.git("rev-parse", "HEAD")
        stream = [
            "blob",
            "mark :1",
            "data 1",
            "x",
            "commit refs/heads/bulk-case",
            "committer t <t@example.com> 1700000000 +0000",
            "data 4",
            "bulk",
            f"from {parent_sha}",
            *(f"M 100644 :1 {rel_path}" for rel_path in paths),
            "done\n",
        ]
        subprocess.run(
            ["git", "fast-import", "--quiet", "--force"],
            cwd=self.root,
            input="\n".join(stream),
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, **GIT_ENV},
        )
        return self.git("rev-parse", "refs/heads/bulk-case")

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

    def test_recorded_benchmark_paths_exist_in_checkout(self) -> None:
        for rel_path in RECORDED_BENCHMARK_PATHS:
            with self.subTest(path=rel_path):
                self.assertTrue((PROJECT / rel_path).is_file(), f"missing recorded benchmark file: {rel_path}")

    def test_recorded_benchmark_only_diff_triggers_shared_and_heavy_gates(self) -> None:
        for rel_path in RECORDED_BENCHMARK_PATHS:
            self.base = self.git("rev-parse", "HEAD")
            self.head = self.commit(rel_path, f"updated {rel_path}\n")
            for job in ("scope", "shared-tests"):
                with self.subTest(path=rel_path, job=job, label="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(path=rel_path, job=job, label="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": "true"},
                    )
                with self.subTest(path=rel_path, job=job, event="push"):
                    self.assertEqual(
                        self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
            with self.subTest(path=rel_path, job="csv-quality"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="csv-quality"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(path=rel_path, draft=True):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="scope", PR_DRAFT="true", PR_LABELS="run-heavy"),
                    {"run": "false", "inventory": "false", "heavy": "false"},
                )

    def test_recorded_benchmark_plus_doc_diff_still_runs_shared_and_heavy(self) -> None:
        self.base = self.git("rev-parse", "HEAD")
        for rel_path, content in (
            ("docs/notes.md", "doc edit\n"),
            ("verification/6a-arm1-oos/root/benchmarks/freeze.json", "{}\n"),
        ):
            (self.root / rel_path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel_path).write_text(content, encoding="utf-8")
        self.git("add", "--all")
        self.git("commit", "--quiet", "-m", "mixed change")
        self.head = self.git("rev-parse", "HEAD")
        self.assertEqual(
            self.scope("pull_request", GITHUB_JOB="scope", PR_LABELS="run-heavy"),
            {"run": "true", "inventory": "false", "heavy": "true"},
        )

    def test_renaming_recorded_benchmark_to_unread_path_triggers_shared_and_heavy_gates(self) -> None:
        cases = (
            (
                "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel.csv",
                "verification/archive/panel.csv",
            ),
            (
                "verification/6a-arm1-oos/root/benchmarks/freeze.json",
                "docs/archived-freeze.json",
            ),
        )
        for src, dst in cases:
            self.commit(src, f"recorded content for {src}\n")
            self.base = self.git("rev-parse", "HEAD")
            (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
            self.git("mv", src, dst)
            self.git("commit", "--quiet", "-m", f"rename {src} to {dst}")
            self.head = self.git("rev-parse", "HEAD")
            # Confirm default git diff collapses the move to dst alone, so this test
            # genuinely exercises --no-renames in gate-scope.sh.
            self.assertEqual(self.git("diff", "--name-only", self.base, self.head).splitlines(), [dst])
            for job in ("scope", "shared-tests"):
                with self.subTest(src=src, dst=dst, job=job, label="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(src=src, dst=dst, job=job, label="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": "true"},
                    )
                with self.subTest(src=src, dst=dst, job=job, event="push"):
                    self.assertEqual(
                        self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
            with self.subTest(src=src, dst=dst, job="csv-quality"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="csv-quality"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

    def test_other_verification_paths_remain_unread_by_shared_and_heavy(self) -> None:
        for rel_path in UNREAD_VERIFICATION_PATHS:
            self.base = self.git("rev-parse", "HEAD")
            self.head = self.commit(rel_path, f"other {rel_path}\n")
            for job in ("scope", "shared-tests"):
                with self.subTest(path=rel_path, job=job):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "false", "inventory": "false", "heavy": "false"},
                    )

    def test_recorded_tuning_freeze_exists_in_checkout(self) -> None:
        self.assertTrue(
            (PROJECT / RECORDED_TUNING_FREEZE_PATH).is_file(),
            f"missing recorded tuning freeze: {RECORDED_TUNING_FREEZE_PATH}",
        )

    def test_recorded_tuning_freeze_modification_triggers_shared_gate_only(self) -> None:
        self.commit(RECORDED_TUNING_FREEZE_PATH, '{"version": 1}\n')
        self.base = self.git("rev-parse", "HEAD")
        self.head = self.commit(RECORDED_TUNING_FREEZE_PATH, '{"version": 2}\n')
        self.assertEqual(
            self.git("diff", "--name-status", self.base, self.head).splitlines(),
            [f"M\t{RECORDED_TUNING_FREEZE_PATH}"],
        )
        for job in ("scope", "shared-tests"):
            with self.subTest(job=job, label="none"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(job=job, label="run-heavy"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(job=job, event="push"):
                self.assertEqual(
                    self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
        with self.subTest(job="csv-quality"):
            self.assertEqual(
                self.scope("pull_request", GITHUB_JOB="csv-quality"),
                {"run": "true", "inventory": "false", "heavy": "false"},
            )
        with self.subTest(draft=True):
            self.assertEqual(
                self.scope("pull_request", GITHUB_JOB="scope", PR_DRAFT="true", PR_LABELS="run-heavy"),
                {"run": "false", "inventory": "false", "heavy": "false"},
            )

    def test_recorded_tuning_freeze_deletion_triggers_shared_gate_only(self) -> None:
        self.commit(RECORDED_TUNING_FREEZE_PATH, '{"version": 1}\n')
        self.base = self.git("rev-parse", "HEAD")
        self.git("rm", "--quiet", RECORDED_TUNING_FREEZE_PATH)
        self.git("commit", "--quiet", "-m", "delete tuning freeze")
        self.head = self.git("rev-parse", "HEAD")
        self.assertEqual(
            self.git("diff", "--name-status", self.base, self.head).splitlines(),
            [f"D\t{RECORDED_TUNING_FREEZE_PATH}"],
        )
        for job in ("scope", "shared-tests"):
            with self.subTest(job=job, label="none"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(job=job, label="run-heavy"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(job=job, event="push"):
                self.assertEqual(
                    self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
        with self.subTest(job="csv-quality"):
            self.assertEqual(
                self.scope("pull_request", GITHUB_JOB="csv-quality"),
                {"run": "true", "inventory": "false", "heavy": "false"},
            )

    def test_recorded_tuning_freeze_rename_and_bulk_diffs_trigger_shared_gate_only(self) -> None:
        dst = "verification/archive/tuning-freeze.json"
        self.commit(RECORDED_TUNING_FREEZE_PATH, '{"version": 1}\n')
        self.base = self.git("rev-parse", "HEAD")
        (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
        self.git("mv", RECORDED_TUNING_FREEZE_PATH, dst)
        self.git("commit", "--quiet", "-m", "rename tuning freeze")
        self.head = self.git("rev-parse", "HEAD")
        self.assertEqual(self.git("diff", "--name-only", self.base, self.head).splitlines(), [dst])
        for job in ("scope", "shared-tests"):
            with self.subTest(case="rename", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

        anchor = self.git("rev-parse", "HEAD")
        self.base = anchor
        self.head = self.commit_paths((RECORDED_TUNING_FREEZE_PATH, *BULK_VERIFICATION_PATHS), parent=anchor)
        for job in ("scope", "shared-tests"):
            with self.subTest(case="bulk", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

    def test_starter_notebook_guard_only_diff_triggers_heavy_with_run_heavy_label(self) -> None:
        guard_path = "notebook/tests/test_starter_notebook.py"
        self.assertTrue((PROJECT / guard_path).is_file(), f"missing guard module: {guard_path}")
        anchor = self.git("rev-parse", "HEAD")
        self.base = anchor
        self.head = self.commit_paths((guard_path,), parent=anchor)
        for job in ("scope", "shared-tests"):
            with self.subTest(path=guard_path, job=job, label="run-heavy"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "true"},
                )
            with self.subTest(path=guard_path, job=job, label="none"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(path=guard_path, job=job, event="push"):
                self.assertEqual(
                    self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
        with self.subTest(path=guard_path, draft=True):
            self.assertEqual(
                self.scope("pull_request", GITHUB_JOB="scope", PR_DRAFT="true", PR_LABELS="run-heavy"),
                {"run": "false", "inventory": "false", "heavy": "false"},
            )
        for non_heavy_path in (
            "notebook/tests/test_recorded_benchmark_cells.py",
            "notebook/tests/test_starter_notebook_py",
            "notebook/tests/test_starter_notebook.py.bak",
        ):
            self.head = self.commit_paths((non_heavy_path,), parent=anchor)
            with self.subTest(path=non_heavy_path):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="scope", PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

    def test_ordinary_diff_scope_classifications(self) -> None:
        cases = (
            ("docs/notes.md", "scope", "run-heavy", {"run": "false", "inventory": "false", "heavy": "false"}),
            ("docs/notes.md", "csv-quality", "run-heavy", {"run": "false", "inventory": "false", "heavy": "false"}),
            ("data/derived-v5/sample.csv", "scope", "", {"run": "true", "inventory": "true", "heavy": "false"}),
            ("data/derived-v5/sample.csv", "scope", "run-heavy", {"run": "true", "inventory": "true", "heavy": "true"}),
            ("data/derived-v5/sample.csv", "csv-quality", "", {"run": "true", "inventory": "true", "heavy": "false"}),
            ("ci/check_csv_quality.py", "scope", "run-heavy", {"run": "false", "inventory": "false", "heavy": "false"}),
            ("ci/check_csv_quality.py", "csv-quality", "", {"run": "true", "inventory": "true", "heavy": "false"}),
            ("tests/shared/test_misc.py", "scope", "run-heavy", {"run": "true", "inventory": "false", "heavy": "false"}),
            ("tests/shared/test_misc.py", "csv-quality", "", {"run": "true", "inventory": "false", "heavy": "false"}),
            ("notebook/Abacus_Unified_STGNN_FINAL.py", "scope", "", {"run": "true", "inventory": "false", "heavy": "false"}),
            ("notebook/Abacus_Unified_STGNN_FINAL.py", "scope", "run-heavy", {"run": "true", "inventory": "false", "heavy": "true"}),
        )
        anchor = self.git("rev-parse", "HEAD")
        for rel_path, job, labels, expected in cases:
            self.base = anchor
            self.head = self.commit_paths((rel_path,), parent=anchor)
            with self.subTest(path=rel_path, job=job, labels=labels):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS=labels),
                    expected,
                )

    def test_large_diff_recorded_benchmark_plus_5000_verification_files_avoids_sigpipe(self) -> None:
        self.base = self.git("rev-parse", "HEAD")
        self.head = self.commit_paths(
            (
                "verification/6a-arm1-oos/root/panels/benchmarks-validation/panel.csv",
                *BULK_VERIFICATION_PATHS,
            ),
            parent=self.base,
        )
        for job in ("scope", "shared-tests"):
            with self.subTest(job=job, labels="run-heavy"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "true"},
                )
            with self.subTest(job=job, labels="none"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

    def test_large_diff_inventory_and_read_inputs_plus_5000_unread_files_avoid_sigpipe(self) -> None:
        anchor = self.git("rev-parse", "HEAD")
        cases = (
            ("data/derived-v5/sample.csv", BULK_VERIFICATION_PATHS, "scope", "run-heavy",
             {"run": "true", "inventory": "true", "heavy": "true"}),
            ("data/derived-v5/sample.csv", BULK_VERIFICATION_PATHS, "scope", "",
             {"run": "true", "inventory": "true", "heavy": "false"}),
            ("data/derived-v5/sample.csv", BULK_DOC_PATHS, "csv-quality", "",
             {"run": "true", "inventory": "true", "heavy": "false"}),
            ("tests/shared/test_misc.py", BULK_VERIFICATION_PATHS, "scope", "run-heavy",
             {"run": "true", "inventory": "false", "heavy": "false"}),
        )
        for rel_path, bulk_paths, job, labels, expected in cases:
            self.base = anchor
            self.head = self.commit_paths((rel_path, *bulk_paths), parent=anchor)
            with self.subTest(path=rel_path, job=job, labels=labels):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS=labels),
                    expected,
                )

    def test_large_diff_with_only_5000_unread_files_still_skips(self) -> None:
        anchor = self.git("rev-parse", "HEAD")
        self.base = anchor
        self.head = self.commit_paths(BULK_VERIFICATION_PATHS, parent=anchor)
        for job in ("scope", "shared-tests"):
            with self.subTest(bulk="verification", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "false", "inventory": "false", "heavy": "false"},
                )
        self.head = self.commit_paths(BULK_DOC_PATHS, parent=anchor)
        for job in ("scope", "csv-quality"):
            with self.subTest(bulk="docs", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "false", "inventory": "false", "heavy": "false"},
                )

    def test_preregistration_paths_exist_in_checkout(self) -> None:
        for rel_path, _ in PREREGISTRATION_PATHS:
            with self.subTest(path=rel_path):
                self.assertTrue((PROJECT / rel_path).is_file(), f"missing preregistration file: {rel_path}")

    def test_preregistration_one_byte_modification_triggers_shared_gate(self) -> None:
        initial = "v1.4 frozen\n"
        modified = initial + " "
        self.assertEqual(len(modified.encode("utf-8")) - len(initial.encode("utf-8")), 1)
        for rel_path, expected_heavy in PREREGISTRATION_PATHS:
            self.commit(rel_path, initial)
            self.base = self.git("rev-parse", "HEAD")
            self.head = self.commit(rel_path, modified)
            self.assertEqual(
                self.git("diff", "--name-status", self.base, self.head).splitlines(),
                [f"M\t{rel_path}"],
            )
            for job in ("scope", "shared-tests"):
                with self.subTest(path=rel_path, job=job, label="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(path=rel_path, job=job, label="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": expected_heavy},
                    )
                with self.subTest(path=rel_path, job=job, event="push"):
                    self.assertEqual(
                        self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
            with self.subTest(path=rel_path, job="csv-quality"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="csv-quality"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(path=rel_path, draft=True):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="scope", PR_DRAFT="true", PR_LABELS="run-heavy"),
                    {"run": "false", "inventory": "false", "heavy": "false"},
                )

    def test_preregistration_deletion_triggers_shared_gate(self) -> None:
        for rel_path, expected_heavy in PREREGISTRATION_PATHS:
            self.commit(rel_path, "v1.4 frozen\n")
            self.base = self.git("rev-parse", "HEAD")
            self.git("rm", "--quiet", rel_path)
            self.git("commit", "--quiet", "-m", f"delete {rel_path}")
            self.head = self.git("rev-parse", "HEAD")
            self.assertEqual(
                self.git("diff", "--name-status", self.base, self.head).splitlines(),
                [f"D\t{rel_path}"],
            )
            for job in ("scope", "shared-tests"):
                with self.subTest(path=rel_path, job=job, label="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(path=rel_path, job=job, label="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": expected_heavy},
                    )
                with self.subTest(path=rel_path, job=job, event="push"):
                    self.assertEqual(
                        self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
            with self.subTest(path=rel_path, job="csv-quality"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="csv-quality"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

    def test_preregistration_rename_to_ordinary_doc_triggers_shared_gate(self) -> None:
        cases = (
            (PREREGISTRATION_DOC_PATH, "docs/preregistration-old.md", "true"),
            (PREREGISTRATION_LEDGER_PATH, "docs/archive/preregistration.FROZEN.md", "false"),
        )
        for src, dst, expected_heavy in cases:
            self.commit(src, f"frozen content for {src}\n")
            self.base = self.git("rev-parse", "HEAD")
            (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
            self.git("mv", src, dst)
            self.git("commit", "--quiet", "-m", f"rename {src} to {dst}")
            self.head = self.git("rev-parse", "HEAD")
            self.assertEqual(self.git("diff", "--name-only", self.base, self.head).splitlines(), [dst])
            for job in ("scope", "shared-tests"):
                with self.subTest(src=src, dst=dst, job=job, label="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(src=src, dst=dst, job=job, label="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": expected_heavy},
                    )
                with self.subTest(src=src, dst=dst, job=job, event="push"):
                    self.assertEqual(
                        self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
            with self.subTest(src=src, dst=dst, job="csv-quality"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="csv-quality"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

    def test_preregistration_plus_5000_doc_files_avoids_sigpipe(self) -> None:
        anchor = self.git("rev-parse", "HEAD")
        for rel_path, expected_heavy in PREREGISTRATION_PATHS:
            self.base = anchor
            self.head = self.commit_paths((rel_path, *BULK_DOC_PATHS), parent=anchor)
            for job in ("scope", "shared-tests"):
                with self.subTest(path=rel_path, job=job, labels="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": expected_heavy},
                    )
                with self.subTest(path=rel_path, job=job, labels="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )

    def test_ordinary_and_near_miss_doc_paths_still_skip(self) -> None:
        anchor = self.git("rev-parse", "HEAD")
        for rel_path in UNREAD_DOC_PATHS:
            self.base = anchor
            self.head = self.commit_paths((rel_path,), parent=anchor)
            for job in ("scope", "shared-tests", "csv-quality"):
                with self.subTest(path=rel_path, job=job):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "false", "inventory": "false", "heavy": "false"},
                    )

    def test_recorded_stgnn_panel_paths_exist_in_checkout(self) -> None:
        for rel_path in RECORDED_STGNN_PANEL_PATHS:
            with self.subTest(path=rel_path):
                self.assertTrue((PROJECT / rel_path).is_file(), f"missing recorded stgnn panel file: {rel_path}")

    def test_recorded_stgnn_panel_single_path_diffs_trigger_shared_gate_only(self) -> None:
        for rel_path in RECORDED_STGNN_PANEL_PATHS:
            self.commit(rel_path, f"v1 {rel_path}\n")
            self.base = self.git("rev-parse", "HEAD")
            self.head = self.commit(rel_path, f"v2 {rel_path}\n")
            self.assertEqual(
                self.git("diff", "--name-status", self.base, self.head).splitlines(),
                [f"M\t{rel_path}"],
            )
            for job in ("scope", "shared-tests"):
                with self.subTest(path=rel_path, job=job, label="none"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(path=rel_path, job=job, label="run-heavy"):
                    self.assertEqual(
                        self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
                with self.subTest(path=rel_path, job=job, event="push"):
                    self.assertEqual(
                        self.scope("push", GITHUB_JOB=job, PUSH_BEFORE=self.base, GITHUB_SHA=self.head),
                        {"run": "true", "inventory": "false", "heavy": "false"},
                    )
            with self.subTest(path=rel_path, job="csv-quality"):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="csv-quality"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )
            with self.subTest(path=rel_path, draft=True):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB="scope", PR_DRAFT="true", PR_LABELS="run-heavy"),
                    {"run": "false", "inventory": "false", "heavy": "false"},
                )

    def test_recorded_stgnn_panel_deletion_rename_and_bulk_diffs_trigger_shared_gate_only(self) -> None:
        deleted = "verification/6a-arm1-oos/root/panels/stgnn/mase_reference.csv"
        self.commit(deleted, "fold_id,h,scale\n0,1,1.0\n")
        self.base = self.git("rev-parse", "HEAD")
        self.git("rm", "--quiet", deleted)
        self.git("commit", "--quiet", "-m", "delete stgnn mase reference")
        self.head = self.git("rev-parse", "HEAD")
        self.assertEqual(
            self.git("diff", "--name-status", self.base, self.head).splitlines(),
            [f"D\t{deleted}"],
        )
        for job in ("scope", "shared-tests"):
            with self.subTest(case="delete", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

        src = "verification/6a-arm1-oos/root/panels/stgnn/panel.csv"
        dst = "verification/archive/stgnn-panel.csv"
        self.commit(src, "model_id,value\nstgnn,1.0\n")
        self.base = self.git("rev-parse", "HEAD")
        (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
        self.git("mv", src, dst)
        self.git("commit", "--quiet", "-m", "rename stgnn panel")
        self.head = self.git("rev-parse", "HEAD")
        self.assertEqual(self.git("diff", "--name-only", self.base, self.head).splitlines(), [dst])
        for job in ("scope", "shared-tests"):
            with self.subTest(case="rename", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )

        anchor = self.git("rev-parse", "HEAD")
        self.base = anchor
        self.head = self.commit_paths(
            ("verification/6a-arm1-oos/root/panels/stgnn/panel_manifest.json", *BULK_VERIFICATION_PATHS),
            parent=anchor,
        )
        for job in ("scope", "shared-tests"):
            with self.subTest(case="bulk", job=job):
                self.assertEqual(
                    self.scope("pull_request", GITHUB_JOB=job, PR_LABELS="run-heavy"),
                    {"run": "true", "inventory": "false", "heavy": "false"},
                )


if __name__ == "__main__":
    unittest.main()
