from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from _vast_helpers import stub as write_stub

ROOT = Path(__file__).resolve().parents[2]
HOST_PREP_SCRIPT = ROOT / "scripts/vast/host_prep.sh"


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
        # Flag files in the harness directory switch a stub into a failing or alternate mode.
        self.flags = directory / "flags"
        self.flags.mkdir()
        self.holds = directory / "holds"
        self.sleeps = directory / "sleeps"
        self.arch = directory / "arch"
        self.arch.write_text("x86_64\n", encoding="utf-8")
        flag = lambda name: f'[[ -e "{self.flags}/{name}" ]]'  # noqa: E731
        write_stub(self.bin, "uname", f'[[ "$1" == "-r" ]] && echo 6.8.0-1-generic || /bin/cat "{self.arch}"')
        write_stub(self.bin, "getent", log + "\nexit 2")
        for name in ("useradd", "usermod", "install", "chown"):
            write_stub(self.bin, name, log)
        write_stub(self.bin, "nvidia-smi", log + f"\n{flag('nvidia-smi-fails')} && exit 1\nexit 0")
        write_stub(self.bin, "nvidia-container-cli", log + f"\n{flag('cli-fails')} && exit 1\nexit 0")
        # A unit named in flags/missing-units makes `systemctl <verb> ... UNIT` exit 5, as for an absent unit.
        write_stub(
            self.bin,
            "systemctl",
            log + f'\nfor arg in "$@"; do grep -qx -- "$arg" "{self.flags}/missing-units" 2>/dev/null && exit 5; done\nexit 0',
        )
        write_stub(self.bin, "sleep", f'echo "$*" >> "{self.sleeps}"')
        # fuser reports the dpkg lock busy (exit 0) for as many calls as flags/busy-calls says, or forever.
        write_stub(
            self.bin,
            "fuser",
            log
            + f'''
if {flag("lock-forever")}; then exit 0; fi
n=$(/bin/cat "{self.flags}/busy-calls" 2>/dev/null || echo 0)
if (( n > 0 )); then echo $((n - 1)) > "{self.flags}/busy-calls"; exit 0; fi
exit 1''',
        )
        for name in ("git", "python3", "tar", "awk", "sha256sum"):
            write_stub(self.bin, name, log)
        write_stub(
            self.bin,
            "docker",
            log + f'''
if [[ "$1" == "info" ]]; then
  if {flag("no-nvidia-runtime")}; then echo '{{"runc":{{}}}}'; else echo '{{"nvidia":{{}},"runc":{{}}}}'; fi
fi''',
        )
        # apt-mark keeps its holds in a file so showhold can report them; flags/hold-is-noop drops them.
        write_stub(
            self.bin,
            "apt-mark",
            log
            + f'''
case "$1" in
  hold) shift; {flag("hold-is-noop")} || printf '%s\\n' "$@" >> "{self.holds}" ;;
  showhold) /bin/cat "{self.holds}" 2>/dev/null || true ;;
esac
exit 0''',
        )
        # The driver and the running kernel's packages, the container toolkit that must not be held,
        # and one package listed but not installed.
        write_stub(
            self.bin,
            "dpkg-query",
            log
            + f"""
if {flag("already-held")}; then
  printf 'hi  nvidia-driver-580-server\\nhi  linux-image-6.8.0-1-generic\\nii  nvidia-container-toolkit\\n'
  exit 0
fi
"""
            + "printf 'ii  nvidia-driver-580-server\\nun  nvidia-utils\\nii  nvidia-container-toolkit\\n"
            "ii  libnvidia-container1\\nii  nvidia-container-toolkit-base\\nii  libnvidia-container-tools\\n"
            "ii  linux-image-6.8.0-1-generic\\n'",
        )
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
            "HOST_PREP_LOCK_TIMEOUT": "3",
            "HOST_PREP_LOCK_POLL": "1",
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

    def flag(self, name: str, content: str = "") -> None:
        (self.flags / name).write_text(content, encoding="utf-8")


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
        for unit in ("apt-daily.timer", "apt-daily-upgrade.timer", "unattended-upgrades.service"):
            self.assertIn(f"systemctl disable --now {unit}", calls)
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

    def test_holds_the_driver_and_running_kernel_but_not_the_container_toolkit(self) -> None:
        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.harness.calls()
        query = next(call for call in calls if call.startswith("dpkg-query"))
        for pattern in ("*nvidia*", "linux-image-6.8.0-1-generic", "linux-headers-6.8.0-1-generic",
                        "linux-modules-6.8.0-1-generic", "linux-modules-extra-6.8.0-1-generic"):
            self.assertIn(pattern, query)
        self.assertNotIn("linux-image-*", query)  # other installed kernels stay upgradeable
        hold = next(call for call in calls if call.startswith("apt-mark hold"))
        self.assertEqual(hold, "apt-mark hold nvidia-driver-580-server linux-image-6.8.0-1-generic")
        for toolkit in ("nvidia-container-toolkit", "libnvidia-container"):
            self.assertNotIn(toolkit, hold)

    def test_a_rerun_on_a_held_host_keeps_the_holds_without_warning(self) -> None:
        # dpkg reports a held package as `hi`, not `ii`, so a rerun used to find nothing to hold.
        self.harness.flag("already-held")
        self.harness.holds.write_text("nvidia-driver-580-server\nlinux-image-6.8.0-1-generic\n", encoding="utf-8")

        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("no apt-managed", result.stderr)
        self.assertIn("apt-mark hold nvidia-driver-580-server linux-image-6.8.0-1-generic", self.harness.calls())

    def test_confirms_the_holds_with_showhold(self) -> None:
        self.harness.run("--operator", "abacus")

        calls = self.harness.calls()
        self.assertIn("apt-mark showhold", calls)
        self.assertLess(
            next(i for i, c in enumerate(calls) if c.startswith("apt-mark hold")),
            calls.index("apt-mark showhold"),
        )

    def test_fails_when_a_requested_hold_did_not_take(self) -> None:
        self.harness.flag("hold-is-noop")

        result = self.harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nvidia-driver-580-server", result.stderr)
        self.assertNotIn("host prep complete", result.stdout)
        self.assertFalse([c for c in self.harness.calls() if c.startswith("useradd")])

    def test_a_missing_upgrade_unit_does_not_abort_host_prep(self) -> None:
        self.harness.flag("missing-units", "unattended-upgrades.service\n")

        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unattended-upgrades.service", result.stderr)  # said, not silent
        self.assertIn("host prep complete", result.stdout)
        self.assertTrue([c for c in self.harness.calls() if c.startswith("apt-mark hold")])

    def test_stops_an_upgrade_already_running_before_any_apt_get(self) -> None:
        fresh = Path(self._temporary.name) / "fresh"
        fresh.mkdir()
        harness = HostPrepHarness(fresh)
        harness.add_nvidia_source()

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = harness.calls()
        stop = calls.index("systemctl stop apt-daily.service apt-daily-upgrade.service")
        first_apt = next(i for i, call in enumerate(calls) if call.startswith("apt-get"))
        self.assertLess(stop, first_apt, calls)

    def test_waits_for_the_dpkg_lock_before_apt_get(self) -> None:
        fresh = Path(self._temporary.name) / "fresh"
        fresh.mkdir()
        harness = HostPrepHarness(fresh)
        harness.add_nvidia_source()
        harness.flag("busy-calls", "2")

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(harness.sleeps.read_text(encoding="utf-8").splitlines(), ["1", "1"])
        calls = harness.calls()
        first_apt = next(i for i, call in enumerate(calls) if call.startswith("apt-get"))
        self.assertEqual(len([c for c in calls[:first_apt] if c.startswith("fuser")]), 3)  # 2 busy, then free
        self.assertTrue(all("DPkg::Lock::Timeout=3" in c for c in calls if c.startswith("apt-get")))

    def test_gives_up_when_the_dpkg_lock_never_frees(self) -> None:
        fresh = Path(self._temporary.name) / "fresh"
        fresh.mkdir()
        harness = HostPrepHarness(fresh)
        harness.add_nvidia_source()
        harness.flag("lock-forever")

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dpkg lock", result.stderr)
        self.assertFalse([c for c in harness.calls() if c.startswith(("apt-get", "apt-mark hold"))])


class HostPrepBranchTests(unittest.TestCase):
    """The fail-closed and idempotency branches of the root bootstrap of a rented VM."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    def harness(self, **kwargs: bool) -> HostPrepHarness:
        harness = HostPrepHarness(self.directory, **kwargs)
        harness.add_nvidia_source()
        return harness

    def no_operator_created(self, harness: HostPrepHarness) -> None:
        self.assertFalse([c for c in harness.calls() if c.startswith(("useradd", "usermod", "install"))])

    def test_restarts_docker_when_nvidia_ctk_changes_daemon_json_on_an_installed_toolkit(self) -> None:
        harness = self.harness(toolkit_installed=True)  # daemon.json starts without the nvidia runtime

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("systemctl restart docker", harness.calls())

    def test_fails_when_docker_does_not_list_the_nvidia_runtime(self) -> None:
        harness = self.harness(toolkit_installed=True)
        harness.flag("no-nvidia-runtime")

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nvidia runtime", result.stderr)
        self.no_operator_created(harness)

    def test_refuses_another_ubuntu_release(self) -> None:
        harness = self.harness()
        harness.os_release.write_text('ID="ubuntu"\nVERSION_ID="24.04"\n', encoding="utf-8")

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected Ubuntu 22.04", result.stderr)
        self.assertEqual([c for c in harness.calls() if c.startswith(("apt-get", "useradd", "systemctl"))], [])

    def test_refuses_another_cpu_architecture(self) -> None:
        harness = self.harness()
        harness.arch.write_text("aarch64\n", encoding="utf-8")

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("aarch64", result.stderr)
        self.assertEqual([c for c in harness.calls() if c.startswith(("apt-get", "useradd", "systemctl"))], [])

    def test_installs_the_operators_authorized_keys_from_roots(self) -> None:
        harness = self.harness(toolkit_installed=True)
        keys = harness.directory / "home" / "abacus" / ".ssh" / "authorized_keys"

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = harness.calls()
        self.assertIn(f"install -d -m 700 -o abacus -g abacus {keys.parent}", calls)
        self.assertIn(f"install -m 600 -o abacus -g abacus {harness.root_keys} {keys}", calls)

    def test_keeps_the_operators_existing_authorized_keys_on_a_rerun(self) -> None:
        harness = self.harness(toolkit_installed=True)
        keys = harness.directory / "home" / "abacus" / ".ssh" / "authorized_keys"
        keys.parent.mkdir(parents=True)
        keys.write_text("ssh-ed25519 AAAA teammate\n", encoding="utf-8")

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse([c for c in harness.calls() if c.startswith("install")], harness.calls())

    def test_fails_when_nvidia_container_cli_cannot_see_the_gpu(self) -> None:
        harness = self.harness(toolkit_installed=True)
        harness.flag("cli-fails")

        result = harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("host prep complete", result.stdout)
        self.no_operator_created(harness)

    def test_refreshes_the_package_index_before_installing(self) -> None:
        harness = self.harness()

        result = harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = harness.calls()
        update = next(i for i, call in enumerate(calls) if call.startswith("apt-get") and " update" in call)
        install = next(i for i, call in enumerate(calls) if call.startswith("apt-get") and " install" in call)
        self.assertLess(update, install)


class HostPrepHardeningTests(unittest.TestCase):
    """Box hardening against systemd daemon-reload GPU revocation and driver state loss."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.harness = HostPrepHarness(Path(self._temporary.name), toolkit_installed=True)
        self.harness.add_nvidia_source()

    def test_stops_and_masks_snapd_units_and_disables_apt_timers(self) -> None:
        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.harness.calls()
        for unit in ("snapd.service", "snapd.socket", "snapd.seeded.service"):
            self.assertIn(f"systemctl stop {unit}", calls)
            self.assertIn(f"systemctl mask {unit}", calls)
            self.assertLess(calls.index(f"systemctl stop {unit}"), calls.index(f"systemctl mask {unit}"), calls)
        for unit in ("apt-daily.timer", "apt-daily-upgrade.timer", "unattended-upgrades.service"):
            self.assertIn(f"systemctl disable --now {unit}", calls)
        for timer in ("apt-daily.timer", "apt-daily-upgrade.timer"):
            self.assertIn(f"systemctl mask {timer}", calls)
            self.assertLess(calls.index(f"systemctl disable --now {timer}"), calls.index(f"systemctl mask {timer}"), calls)

    def test_missing_apt_timer_warns_without_aborting_mask(self) -> None:
        self.harness.flag("missing-units", "apt-daily.timer\n")

        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("apt-daily.timer", result.stderr)
        self.assertIn("systemctl mask apt-daily-upgrade.timer", self.harness.calls())
        self.assertIn("host prep complete", result.stdout)

    def test_missing_snapd_units_warn_without_aborting(self) -> None:
        self.harness.flag("missing-units", "snapd.service\nsnapd.seeded.service\n")

        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("snapd.service", result.stderr)
        self.assertIn("snapd.seeded.service", result.stderr)
        self.assertIn("systemctl mask snapd.socket", self.harness.calls())
        self.assertIn("host prep complete", result.stdout)

    def test_enables_nvidia_persistence_mode(self) -> None:
        result = self.harness.run("--operator", "abacus")

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.harness.calls()
        self.assertIn("nvidia-smi -pm 1", calls)
        self.assertLess(calls.index("nvidia-smi -pm 1"), calls.index("useradd --create-home --shell /bin/bash abacus"))

    def test_fails_closed_when_nvidia_persistence_mode_fails(self) -> None:
        self.harness.flag("nvidia-smi-fails")

        result = self.harness.run("--operator", "abacus")

        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("host prep complete", result.stdout)
        self.assertFalse([c for c in self.harness.calls() if c.startswith("useradd")])


if __name__ == "__main__":
    unittest.main()
