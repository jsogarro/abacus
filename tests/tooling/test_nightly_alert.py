"""A broken nightly run opens an issue on any outcome but success, and blocks pull requests until it is closed."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

import yaml

PROJECT = Path(__file__).resolve().parents[2]
WORKFLOW = PROJECT / ".github" / "workflows" / "shared-tests.yml"
BLOCK = PROJECT / ".github" / "scripts" / "nightly-block.sh"


def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def runs(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


class NightlyAlert(unittest.TestCase):
    def test_alert_is_a_separate_job_so_a_timeout_still_reaches_it(self):
        # A job killed by timeout-minutes runs none of its own later steps, so the alert cannot live inside it.
        alerts = [job for name, job in workflow()["jobs"].items() if "gh issue create" in runs(job)]
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        needs = alert.get("needs")
        for job in ("scope", "core", "heavy", "shared-tests"):
            self.assertIn(job, needs)
        condition = alert["if"]
        self.assertIn("always()", condition)
        self.assertIn("github.event_name == 'schedule'", condition)
        for job in needs:
            self.assertIn(f"needs.{job}.result != 'success'", condition)
        for job in ("scope", "core", "heavy"):   # the alert says which job failed
            self.assertIn(f"needs.{job}.result", alert["steps"][0]["env"]["RESULT"])
        self.assertEqual(alert["permissions"].get("issues"), "write")

    def test_the_jobs_read_issues_but_never_write_them(self):
        for name, job in workflow()["jobs"].items():
            if name != "nightly-alert":
                self.assertNotIn("gh issue create", runs(job))
                self.assertNotIn("gh issue comment", runs(job))
                self.assertNotEqual(job["permissions"].get("issues"), "write")
        self.assertEqual(workflow()["jobs"]["scope"]["permissions"].get("issues"), "read")

    def test_the_block_runs_right_after_checkout_on_every_pull_request(self):
        # Before the scope check, which would otherwise skip the job's work on a docs-only pull request.
        steps = workflow()["jobs"]["scope"]["steps"]
        self.assertIn("checkout", steps[0]["uses"])
        first = steps[1]
        self.assertIn("nightly-block.sh", first["run"])
        self.assertEqual(first["if"], "github.event_name == 'pull_request'")

    def test_alert_and_block_share_one_issue_title(self):
        flow = workflow()
        self.assertTrue(flow["env"]["NIGHTLY_ISSUE_TITLE"])
        alert = flow["jobs"]["nightly-alert"]
        self.assertIn("$NIGHTLY_ISSUE_TITLE", runs(alert))
        self.assertNotIn("failed on main\"", runs(alert))   # no second copy of the title

    def test_the_required_check_keeps_its_name_and_waits_for_every_tier(self):
        # Main's ruleset requires abacus-shared-tests by name; it must stay red when the heavy tier fails.
        jobs = workflow()["jobs"]
        gate = jobs["shared-tests"]
        self.assertEqual(gate["name"], "abacus-shared-tests")
        self.assertEqual(set(gate["needs"]), {"scope", "core", "heavy"})
        self.assertEqual(gate["if"], "always()")
        names = [job.get("name") for job in jobs.values()]
        self.assertEqual(names.count("abacus-shared-tests"), 1)

    def test_heavy_runs_one_file_per_job_with_the_full_time_limit_and_no_file_is_missed(self):
        job = workflow()["jobs"]["heavy"]
        self.assertEqual(job["timeout-minutes"], 360)
        self.assertFalse(job["strategy"]["fail-fast"])
        files = job["strategy"]["matrix"]["file"]
        on_disk = sorted(path.name for path in (PROJECT / "tests" / "heavy").glob("test*.py"))
        self.assertEqual(sorted(files), on_disk)
        self.assertIn("--pattern", runs(job))
        self.assertIn("needs.scope.outputs.heavy == 'true'", job["if"])


class NightlyBlock(unittest.TestCase):
    def block(self, *, open_issue: str = "", labels: str = "", gh_fails: bool = False) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            calls = Path(tmp) / "calls"
            gh = Path(tmp) / "gh"
            gh.write_text(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                echo "$*" >> {calls}
                {"exit 3" if gh_fails else f"printf '%s' '{open_issue}'"}
                """))
            gh.chmod(0o755)
            env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}", "GITHUB_REPOSITORY": "o/r",
                   "NIGHTLY_ISSUE_TITLE": "Nightly abacus-shared-tests failed on main", "PR_LABELS": labels}
            result = subprocess.run(["bash", str(BLOCK)], env=env, capture_output=True, text=True)
            self.gh_called = calls.exists()
            return result

    def test_an_open_nightly_issue_blocks_the_pull_request(self):
        result = self.block(open_issue="42")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("#42", result.stdout + result.stderr)
        self.assertIn("fixes-nightly", result.stdout + result.stderr)

    def test_no_open_issue_passes(self):
        self.assertEqual(self.block().returncode, 0)

    def test_the_fix_pull_request_is_not_blocked(self):
        result = self.block(open_issue="42", labels="run-heavy,fixes-nightly")
        self.assertEqual(result.returncode, 0)
        self.assertFalse(self.gh_called)

    def test_a_similar_label_does_not_unblock(self):
        self.assertNotEqual(self.block(open_issue="42", labels="fixes-nightly-later").returncode, 0)

    def test_a_failed_lookup_blocks_rather_than_passes(self):
        self.assertNotEqual(self.block(gh_fails=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
