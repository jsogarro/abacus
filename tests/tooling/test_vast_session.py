from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SESSION = ROOT / "scripts/vast/session.sh"
LOCK = ROOT / "infra/vast/requirements-operator.lock"
REQUIREMENTS = ROOT / "infra/vast/requirements-operator.in"
MANAGE = ROOT / "scripts/vast/manage.py"


def pinned_cli_version() -> str:
    match = re.search(r'^PINNED_CLI_VERSION = "([^"]+)"', MANAGE.read_text(encoding="utf-8"), re.M)
    assert match
    return match.group(1)


FAKE_PYTHON = """#!/usr/bin/env bash
# Stand-in interpreter: `-m venv DIR` builds a venv whose pip records its
# arguments and whose vastai reports $FAKE_VASTAI_VERSION.
set -euo pipefail
if [[ "$1 $2" == "-m venv" ]]; then
    mkdir -p "$3/bin"
    cat > "$3/bin/python" <<'PY'
#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_PIP_LOG"
PY
    cat > "$3/bin/vastai" <<'PY'
#!/usr/bin/env bash
printf '%s\\n' "$FAKE_VASTAI_VERSION"
PY
    chmod +x "$3/bin/python" "$3/bin/vastai"
    exit 0
fi
exit 9
"""


class SessionInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.python = self.tmp / "python3.12"
        self.python.write_text(FAKE_PYTHON, encoding="utf-8")
        self.python.chmod(0o755)
        self.venv = self.tmp / "venv"
        self.pip_log = self.tmp / "pip.log"

    def run_install(self, version: str) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "ABACUS_VAST_PYTHON": str(self.python),
            "ABACUS_VAST_VENV": str(self.venv),
            "FAKE_PIP_LOG": str(self.pip_log),
            "FAKE_VASTAI_VERSION": version,
        }
        return subprocess.run(
            ["bash", str(SESSION), "install"], capture_output=True, text=True, env=env, check=False
        )

    def test_lock_pins_the_cli_version_manage_enforces_with_hashes(self) -> None:
        version = pinned_cli_version()
        self.assertIn(f"vastai=={version}", REQUIREMENTS.read_text(encoding="utf-8"))
        lock = LOCK.read_text(encoding="utf-8")
        self.assertRegex(lock, rf"(?m)^vastai=={re.escape(version)} \\\n    --hash=sha256:[0-9a-f]{{64}}")
        for requirement in re.findall(r"(?m)^[A-Za-z0-9][^\s]*==[^\s]+.*$", lock):
            self.assertTrue(requirement.rstrip().endswith("\\"), f"unhashed requirement: {requirement}")

    def test_install_uses_hash_locked_binary_only_pip_and_prints_vastai_bin(self) -> None:
        result = self.run_install(pinned_cli_version())
        self.assertEqual(result.returncode, 0, result.stderr)
        pip_args = self.pip_log.read_text(encoding="utf-8")
        self.assertIn("--require-hashes", pip_args)
        self.assertIn("--only-binary=:all:", pip_args)
        self.assertIn(f"-r {LOCK}", pip_args)
        self.assertIn(f'export VASTAI_BIN="{self.venv}/bin/vastai"', result.stdout)

    def test_install_fails_when_installed_cli_version_differs(self) -> None:
        result = self.run_install("0.0.1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected vastai", result.stderr)
        self.assertNotIn("export VASTAI_BIN", result.stdout)

    def test_unknown_command_prints_usage(self) -> None:
        result = subprocess.run(["bash", str(SESSION), "bogus"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
