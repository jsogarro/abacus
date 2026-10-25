"""The pre-push gate's decisions. Git itself is not needed (the CI image has none)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from scripts import pre_push_check


def decide(changed: set[str], **overrides: object) -> list[str]:
    facts: dict[str, object] = {
        "conflicts": False, "new_definitions": set(), "new_modules": set(), "dead": set(),
        "undocumented": set(), "modules_without_section": set(), "reviewed": True,
    }
    return pre_push_check.evaluate(changed, **(facts | overrides))  # type: ignore[arg-type]


class PrePushDecisionTests(unittest.TestCase):
    def test_clean_reviewed_branch_passes(self) -> None:
        self.assertEqual(decide({"src/abacus_core/model/tcn.py", "tests/shared/test_tcn.py"}), [])

    def test_each_problem_names_its_skill(self) -> None:
        cases = {
            "resolving-merge-conflicts": decide({"README.md"}, conflicts=True),
            "fixing-ci-failures": decide({"notebook/Abacus_Unified_STGNN_FINAL.ipynb"}),
            "finding-dead-code": decide({"src/abacus_core/model/x.py"}, new_definitions={"m:f"}, dead={"m:f"}),
            "documenting-code": decide({"src/abacus_core/model/x.py"}, new_modules={"m"}, modules_without_section={"m"}),
            "reviewing-code": decide({"scripts/x.py"}, reviewed=False),
        }
        for skill, problems in cases.items():
            self.assertEqual(len(problems), 1, skill)
            self.assertIn(skill, problems[0])

    def test_only_this_branchs_additions_block(self) -> None:
        # Existing gaps elsewhere in a touched module are left to their own PRs.
        self.assertEqual(
            decide({"src/abacus_core/model/x.py"}, dead={"m:old"}, undocumented={"m:old"}, modules_without_section={"old"}),
            [],
        )

    def test_manifests_track_top_level_modules_only(self) -> None:
        self.assertTrue(decide({"src/abacus_core/timing.py"}))
        self.assertEqual(decide({"src/abacus_core/model/tcn.py"}), [])
        self.assertEqual(decide({"src/abacus_core/timing.py", "data/derived-v5/master_events.manifest.json"}), [])

    def test_docs_only_change_needs_no_review(self) -> None:
        self.assertEqual(decide({"docs/architecture.md"}, reviewed=False), [])


if __name__ == "__main__":
    unittest.main()
