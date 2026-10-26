"""The pre-push gate's decisions and the Claude guard. No git needed (the CI image has none)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from scripts import code_map, pre_push_check


def decide(changed: set[str], **overrides: object) -> list[str]:
    facts: dict[str, object] = {
        "conflicts": False, "new_definitions": set(), "new_modules": set(), "dead": set(),
        "undocumented": set(), "modules_without_section": set(), "reviewed": True,
    }
    problems, _ = pre_push_check.evaluate(changed, **(facts | overrides))  # type: ignore[arg-type]
    return problems


class PrePushDecisionTests(unittest.TestCase):
    def test_clean_reviewed_branch_passes(self) -> None:
        self.assertEqual(decide({"src/abacus_core/model/tcn.py", "tests/shared/test_tcn.py"}), [])

    def test_each_problem_names_its_skill(self) -> None:
        cases = {
            "fixing-ci-failures": decide({"notebook/Abacus_Unified_STGNN_FINAL.ipynb"}),
            "finding-dead-code": decide({"src/abacus_core/model/x.py"}, new_definitions={"m:f"}, dead={"m:f"}),
            "documenting-code": decide({"src/abacus_core/model/x.py"}, new_modules={"m"}, modules_without_section={"m"}),
            "reviewing-code": decide({"scripts/x.py"}, reviewed=False),
        }
        for skill, problems in cases.items():
            self.assertEqual(len(problems), 1, skill)
            self.assertIn(skill, problems[0])

    def test_conflict_with_main_warns_but_does_not_block(self) -> None:
        problems, warnings = pre_push_check.evaluate(
            {"README.md"}, conflicts=True, new_definitions=set(), new_modules=set(), dead=set(),
            undocumented=set(), modules_without_section=set(), reviewed=True,
        )
        self.assertEqual(problems, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("resolving-merge-conflicts", warnings[0])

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


class PrePushFactTests(unittest.TestCase):
    def test_new_items_compares_names_with_the_base(self) -> None:
        def definition(path: str, name: str) -> code_map.Definition:
            node = ast.parse(f"def {name}(): pass").body[0]
            assert isinstance(node, ast.FunctionDef)
            return code_map.Definition("m", name, path, 1, node)

        defs = [definition("a.py", "old"), definition("a.py", "added"), definition("b.py", "f"), definition("c.py", "untouched")]
        before = {"a.py": {"old"}, "c.py": {"untouched"}}
        new_definitions, new_modules = pre_push_check.new_items(defs, {"a.py", "b.py"}, before.get)
        self.assertEqual(new_definitions, {"a.py:added", "b.py:f"})
        self.assertEqual(new_modules, {"b.py"})

    def test_pushed_commits_skips_deletions_and_duplicates(self) -> None:
        zero, sha = "0" * 40, "a" * 40
        lines = [f"refs/heads/x {sha} refs/heads/x {zero}", f"(delete) {zero} refs/heads/old {sha}", f"refs/tags/t {sha} refs/tags/t {zero}"]
        self.assertEqual(pre_push_check.pushed_commits(lines), [sha])
        self.assertEqual(pre_push_check.pushed_commits([f"(delete) {zero} refs/heads/old {sha}"]), [])


class ClaudeGuardTests(unittest.TestCase):
    """.claude/hooks/guard-push.sh: exit 2 blocks the agent's command."""

    def guard(self, command: str) -> int:
        payload = json.dumps({"tool_input": {"command": command}})
        hook = PROJECT / ".claude" / "hooks" / "guard-push.sh"
        return subprocess.run(["bash", str(hook)], input=payload, text=True, capture_output=True).returncode

    def test_blocks_skipping_hooks_however_spelled(self) -> None:
        flag = "--no-" + "verify"  # built, so this file never contains the flag a hook might scan for
        for command in (f"git push {flag}", f'git commit -m "x" {flag}', f"git push {flag[:8]}", "git -c core.hooksPath=/dev/null push"):
            self.assertEqual(self.guard(command), 2, command)

    def test_allows_normal_pushes_and_enabling_the_hooks(self) -> None:
        for command in ("git push origin HEAD", "git config core.hooksPath .githooks", "ls"):
            self.assertEqual(self.guard(command), 0, command)


if __name__ == "__main__":
    unittest.main()
