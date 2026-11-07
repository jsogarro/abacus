from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = ROOT / "scripts/vast/setup.sh"


def run_shell(body: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", 'source "$1"; shift; ' + body, "vast-setup-git-test", str(SETUP_SCRIPT), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


class VastSetupGitTests(unittest.TestCase):
    def test_origin_accepts_valid_ssh_clone_urls(self) -> None:
        for origin in (
            "ssh://git@github.com/jsogarro/abacus",
            "ssh://git@github.com/jsogarro/abacus.git",
        ):
            with self.subTest(origin=origin), tempfile.TemporaryDirectory() as temporary_directory:
                repository = Path(temporary_directory)
                subprocess.run(
                    ["git", "-C", str(repository), "init", "--quiet"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "-C", str(repository), "remote", "add", "origin", origin],
                    check=True,
                    capture_output=True,
                    text=True,
                )

                result = run_shell('check_abacus_origin "$1"', str(repository))

                self.assertEqual(result.returncode, 0, result.stderr)

    def test_rerun_preserves_output_and_source_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            repository = temporary_root / "source"
            repository.mkdir()
            subprocess.run(["git", "init", "-q", str(repository)], check=True)
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.email", "fixture@example.test"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.name", "Fixture"],
                check=True,
            )
            (repository / "README.md").write_text("fixture source\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repository), "add", "README.md"], check=True)
            subprocess.run(["git", "-C", str(repository), "commit", "-qm", "fixture"], check=True)
            first_source_sha = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            (repository / "NEXT.md").write_text("second fixture snapshot\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repository), "add", "NEXT.md"], check=True)
            subprocess.run(["git", "-C", str(repository), "commit", "-qm", "second fixture"], check=True)
            source_sha = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            data_root = temporary_root / "abacus"
            output_dir = data_root / "outputs"
            output_dir.mkdir(parents=True)
            sentinel = output_dir / "existing-result.csv"
            sentinel.write_text("keep this result\n", encoding="utf-8")

            result = run_shell(
                'ensure_layout "$1"; '
                'ensure_layout "$1"; '
                'first=$(stage_source_snapshot "$2" "$1" "$3"); '
                'second=$(stage_source_snapshot "$2" "$1" "$4"); '
                'second_again=$(stage_source_snapshot "$2" "$1" "$4"); '
                '[[ "$second" == "$second_again" ]]; '
                'link_shared_source "$1" "$first"; '
                'link_shared_source "$1" "$second"; '
                'link_shared_source "$1" "$second"; '
                '[[ "$(readlink "$1/shared/current")" == "$second" ]]',
                str(data_root),
                str(repository),
                first_source_sha,
                source_sha,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep this result\n")
            first_release = data_root / "releases" / first_source_sha
            release = data_root / "releases" / source_sha
            self.assertEqual((first_release / "README.md").read_text(encoding="utf-8"), "fixture source\n")
            self.assertEqual((release / "README.md").read_text(encoding="utf-8"), "fixture source\n")
            self.assertEqual((release / "NEXT.md").read_text(encoding="utf-8"), "second fixture snapshot\n")
            self.assertEqual((release / ".abacus-source-sha").read_text(encoding="utf-8").strip(), source_sha)
            self.assertFalse(os.access(first_release, os.W_OK))
            self.assertFalse(os.access(release, os.W_OK))


if __name__ == "__main__":
    unittest.main()
