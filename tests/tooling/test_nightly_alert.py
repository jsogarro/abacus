"""The nightly heavy run must leave an issue on any outcome but success, including a timeout."""

from __future__ import annotations

from pathlib import Path
import unittest

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "shared-tests.yml"


def jobs() -> dict[str, dict]:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def runs(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


class NightlyAlert(unittest.TestCase):
    def test_alert_is_a_separate_job_so_a_timeout_still_reaches_it(self):
        # A job killed by timeout-minutes runs none of its own later steps, so the alert cannot live inside it.
        alerts = [job for name, job in jobs().items() if name != "shared-tests" and "gh issue create" in runs(job)]
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        needs = alert.get("needs")
        self.assertIn("shared-tests", needs if isinstance(needs, list) else [needs])
        condition = alert["if"]
        self.assertIn("always()", condition)
        self.assertIn("github.event_name == 'schedule'", condition)
        self.assertIn("needs.shared-tests.result != 'success'", condition)
        self.assertEqual(alert["permissions"].get("issues"), "write")

    def test_the_test_job_neither_opens_issues_nor_may(self):
        job = jobs()["shared-tests"]
        self.assertNotIn("gh issue", runs(job))
        self.assertNotIn("issues", job.get("permissions", {}))


if __name__ == "__main__":
    unittest.main()
