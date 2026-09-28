"""Check local verification orchestration without a Docker daemon."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class VerifyLocalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="abacus verify ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "scripts").mkdir()
        self.script = self.root / "scripts/verify-local.sh"
        shutil.copyfile(ROOT / "scripts/verify-local.sh", self.script)
        self.log = self.root / "docker.log"
        self.body = self.root / "checks.sh"
        docker = self.root / "docker"
        docker.write_text('''#!/bin/bash
printf '%s\\n' "$*" >> "$VERIFY_DOCKER_LOG"
if [[ "$1" == "$VERIFY_FAIL_STAGE" ]]; then exit 23; fi
if [[ "$1" == run ]]; then /bin/cat > "$VERIFY_CHECK_BODY"; fi
''')
        docker.chmod(0o755)

    def run_script(self, stage="", args=()):
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.defpath,
                   VERIFY_DOCKER_LOG=str(self.log), VERIFY_CHECK_BODY=str(self.body),
                   VERIFY_FAIL_STAGE=stage)
        return subprocess.run(
            ["bash", str(self.script), *args], cwd=self.root.parent, env=env,
            capture_output=True, text=True, timeout=30,
        )

    def test_builds_correct_checkout_and_verifies_without_publishing_ports(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text().splitlines()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], f"build -t abacus {self.root}")
        self.assertIn(f"source={self.root},target=/work,readonly", calls[2])
        self.assertNotIn("-p ", calls[2])
        self.assertIn("PASS:", result.stdout)
        checks = self.body.read_text()
        runner = "python scripts/run_required_suite.py tests/shared notebook/tests tests/tooling"
        mypy = "python -m mypy --cache-dir /tmp/abacus-mypy-cache"
        self.assertIn(runner, checks)
        self.assertIn(mypy, checks)
        self.assertLess(checks.index(runner), checks.index(mypy))
        self.assertNotIn("python -m unittest discover", checks)
        syntax = subprocess.run(["bash", "-n", str(self.body)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_stops_after_daemon_build_or_container_failure(self):
        for stage, count, status in (("info", 1, 1), ("build", 2, 23), ("run", 3, 23)):
            with self.subTest(stage=stage):
                self.log.write_text("")
                result = self.run_script(stage)
                self.assertEqual(result.returncode, status)
                self.assertEqual(len(self.log.read_text().splitlines()), count)
                self.assertNotIn("PASS:", result.stdout)

    def test_rejects_arguments_before_running_docker(self):
        result = self.run_script(args=("--skip-tests",))
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.log.exists())

    def test_typecheck_runs_after_suite_failure_and_either_failure_stops_export(self):
        self.assertEqual(self.run_script().returncode, 0)
        python = self.root / "python"
        python.write_text('''#!/bin/bash
echo "$*" >> "$CALLS"
case "$*" in
  scripts/run_required_suite.py*) exit "$SUITE_STATUS" ;;
  "-m mypy "*) exit "$TYPECHECK_STATUS" ;;
  notebook/Abacus_Unified_STGNN_FINAL.py) exit 23 ;;
esac
''')
        python.chmod(0o755)
        calls = self.root / "calls"
        for suite, typecheck in ((1, 0), (0, 1), (1, 1), (0, 0)):
            with self.subTest(suite=suite, typecheck=typecheck):
                calls.write_text("")
                result = subprocess.run(
                    ["bash", str(self.body)], capture_output=True, text=True, timeout=10,
                    env={**os.environ, "PATH": f"{self.root}:{os.defpath}",
                         "CALLS": str(calls), "SUITE_STATUS": str(suite),
                         "TYPECHECK_STATUS": str(typecheck)},
                )
                commands = calls.read_text().splitlines()
                self.assertEqual(result.returncode, 1 if suite or typecheck else 23)
                suite_index = next(i for i, c in enumerate(commands)
                                   if c.startswith("scripts/run_required_suite.py"))
                self.assertTrue(commands[suite_index + 1].startswith("-m mypy "))
                self.assertEqual("notebook/Abacus_Unified_STGNN_FINAL.py" in commands,
                                 not (suite or typecheck))


if __name__ == "__main__":
    unittest.main()
