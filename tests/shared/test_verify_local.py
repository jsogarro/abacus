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


if __name__ == "__main__":
    unittest.main()
