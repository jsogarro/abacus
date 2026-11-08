from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HOST_PREP_SCRIPT = ROOT / "scripts/vast/host_prep.sh"


def write_stub(directory: Path, name: str, body: str) -> None:
    stub = directory / name
    stub.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
    stub.chmod(0o755)


class HostPrepHarness:
    """Run host_prep.sh against stub host commands that log every call."""

    def __init__(self, directory: Path, *, euid: str = "0", toolkit_installed: bool = False) -> None:
        self.directory = directory
        self.bin = directory / "bin"
        self.bin.mkdir()
        self.log = directory / "calls.log"
        self.log.touch()
        self.sources = directory / "sources.list.d"
        self.sources.mkdir()
        self.daemon_json = directory / "daemon.json"
        self.daemon_json.write_text('{"runtimes": {}}\n', encoding="utf-8")
        self.os_release = directory / "os-release"
        self.os_release.write_text('ID="ubuntu"\nVERSION_ID="22.04"\n', encoding="utf-8")
        self.root_keys = directory / "root_authorized_keys"
        self.root_keys.write_text("ssh-ed25519 AAAA operator\n", encoding="utf-8")

        log = f'echo "${{0##*/}} $*" >> "{self.log}"'
        write_stub(self.bin, "id", f'[[ "$1" == "-u" ]] && echo {euid}')
        write_stub(self.bin, "uname", "echo x86_64")
        write_stub(self.bin, "getent", log + "\nexit 2")
        for name in ("useradd", "usermod", "install", "chown", "systemctl", "nvidia-container-cli", "nvidia-smi"):
            write_stub(self.bin, name, log)
        for name in ("git", "python3", "tar", "awk", "sha256sum"):
            write_stub(self.bin, name, log)
        write_stub(self.bin, "docker", log + '\n[[ "$1" == "info" ]] && echo \'{"nvidia":{},"runc":{}}\'')
        write_stub(self.bin, "apt-mark", log)
        # One installed driver and kernel package each, and one listed but not installed.
        write_stub(self.bin, "dpkg-query", log + "\nprintf 'ii nvidia-driver-580-server\\nun nvidia-utils\\nii linux-image-6.8.0-1-generic\\n'")
        write_stub(self.bin, "cksum", 'exec /usr/bin/cksum "$@"')
        write_stub(self.bin, "grep", 'exec /usr/bin/grep "$@"')

        # The toolkit's binaries appear only once apt-get installs it.
        toolkit = directory / "toolkit-bin"
        toolkit.mkdir()
        write_stub(toolkit, "nvidia-ctk", log + f'\necho \'{{"runtimes": {{"nvidia": {{}}}}}}\' > "{self.daemon_json}"')
        write_stub(toolkit, "nvidia-container-runtime", "")
        write_stub(
            self.bin,
            "apt-get",
            log + f'\n[[ "$*" == *nvidia-container-toolkit* ]] && /bin/cp "{toolkit}"/* "{self.bin}/"\nexit 0',
        )
        if toolkit_installed:
            for stub in toolkit.iterdir():
                (self.bin / stub.name).write_bytes(stub.read_bytes())
                (self.bin / stub.name).chmod(0o755)

    def add_nvidia_source(self) -> None:
        (self.sources / "nvidia-container-toolkit.list").write_text(
            "deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] "
            "https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH) /\n",
            encoding="utf-8",
        )

    def run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": str(self.bin),
            "HOST_PREP_APT_SOURCES": str(self.sources),
            "HOST_PREP_DOCKER_DAEMON_JSON": str(self.daemon_json),
            "HOST_PREP_OS_RELEASE": str(self.os_release),
            "HOST_PREP_ROOT_AUTHORIZED_KEYS": str(self.root_keys),
            "HOST_PREP_HOME_BASE": str(self.directory / "home"),
        }
        return subprocess.run(
            ["/bin/bash", str(HOST_PREP_SCRIPT), *arguments],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()


class VastHostPrepTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_refuses_to_run_without_root(self) -> None:
        harness = HostPrepHarness(self.directory, euid="1000")
        harness.add_nvidia_source()

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run host prep as root", result.stderr)
        self.assertEqual(harness.calls(), [])

    def test_rejects_an_unsafe_operator_name(self) -> None:
        harness = HostPrepHarness(self.directory)
        harness.add_nvidia_source()

        for name in ("root", "Abacus", "a;b", ""):
            result = harness.run("--operator", name)
            self.assertNotEqual(result.returncode, 0, name)
        self.assertEqual(harness.calls(), [])

    def test_installs_the_pinned_toolkit_and_restarts_docker_when_it_is_missing(self) -> None:
        harness = HostPrepHarness(self.directory)
        harness.add_nvidia_source()

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = harness.calls()
        install = [call for call in calls if call.startswith("apt-get install")]
        self.assertEqual(len(install), 1, calls)
        for package in (
            "nvidia-container-toolkit=1.18.0-1",
            "nvidia-container-toolkit-base=1.18.0-1",
            "libnvidia-container-tools=1.18.0-1",
            "libnvidia-container1=1.18.0-1",
        ):
            self.assertIn(package, install[0].split())
        self.assertIn("nvidia-ctk runtime configure --runtime=docker", calls)
        self.assertIn("systemctl restart docker", calls)
        self.assertIn("nvidia-container-cli info", calls)
        self.assertIn("useradd --create-home --shell /bin/bash abacus", calls)
        self.assertIn("usermod --append --groups docker abacus", calls)

    def test_restarts_docker_after_installing_even_when_its_config_already_names_the_runtime(self) -> None:
        # Vast's image ships daemon.json with the nvidia runtime but no toolkit;
        # Docker detects the runtime only at start, so it must restart.
        harness = HostPrepHarness(self.directory)
        harness.add_nvidia_source()
        harness.daemon_json.write_text('{"runtimes": {"nvidia": {}}}\n', encoding="utf-8")

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("systemctl restart docker", harness.calls())

    def test_rerun_on_a_prepared_host_installs_nothing_and_keeps_docker_running(self) -> None:
        harness = HostPrepHarness(self.directory, toolkit_installed=True)
        harness.add_nvidia_source()
        harness.daemon_json.write_text('{"runtimes": {"nvidia": {}}}\n', encoding="utf-8")

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = harness.calls()
        self.assertFalse([call for call in calls if call.startswith("apt-get")], calls)
        self.assertNotIn("systemctl restart docker", calls)
        self.assertIn("nvidia-container-cli info", calls)

    def test_fails_closed_when_the_nvidia_apt_source_is_missing(self) -> None:
        harness = HostPrepHarness(self.directory)

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NVIDIA container toolkit apt source", result.stderr)
        self.assertFalse([call for call in harness.calls() if call.startswith("apt-get install")])

    def test_installs_packages_for_missing_host_commands(self) -> None:
        harness = HostPrepHarness(self.directory, toolkit_installed=True)
        harness.add_nvidia_source()
        harness.daemon_json.write_text('{"runtimes": {"nvidia": {}}}\n', encoding="utf-8")
        os.remove(harness.bin / "git")
        os.remove(harness.bin / "sha256sum")

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        install = [call for call in harness.calls() if call.startswith("apt-get install")]
        self.assertEqual(len(install), 1, harness.calls())
        self.assertIn("git", install[0].split())
        self.assertIn("coreutils", install[0].split())
        self.assertNotIn("python3", install[0].split())

    def test_does_not_install_drivers_or_docker(self) -> None:
        harness = HostPrepHarness(self.directory)
        harness.add_nvidia_source()
        os.remove(harness.bin / "nvidia-smi")

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nvidia-smi", result.stderr)
        self.assertFalse([call for call in harness.calls() if call.startswith("apt-get")])


if __name__ == "__main__":
    unittest.main()


class HostPrepUpgradeTests(unittest.TestCase):
    """Ubuntu's unattended-upgrade replaced the loaded NVIDIA driver mid-session (2026-11-08)."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.harness = HostPrepHarness(Path(self._temporary.name), toolkit_installed=True)
        self.harness.add_nvidia_source()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_stops_automatic_upgrades_and_holds_the_installed_driver_and_kernel(self) -> None:
        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.harness.calls()
        self.assertIn("systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service", calls)
        self.assertIn("apt-mark hold nvidia-driver-580-server linux-image-6.8.0-1-generic", calls)

    def test_holds_only_after_the_toolkit_install(self) -> None:
        fresh = Path(self._temporary.name) / "fresh"
        fresh.mkdir()
        harness = HostPrepHarness(fresh)
        harness.add_nvidia_source()

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = harness.calls()
        install = next(i for i, call in enumerate(calls) if call.startswith("apt-get install"))
        hold = next(i for i, call in enumerate(calls) if call.startswith("apt-mark hold"))
        self.assertLess(install, hold, calls)
