from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from _vast_helpers import stub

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
        fake_home = self.tmp / "home"
        fake_home.mkdir(exist_ok=True)
        env = {
            **os.environ,
            "HOME": str(fake_home),
            "VASTAI_BIN": str(self.tmp / "nonexistent-vastai"),
            "ABACUS_VAST_PYTHON": str(self.python),
            "ABACUS_VAST_VENV": str(self.venv),
            "FAKE_PIP_LOG": str(self.pip_log),
            "FAKE_VASTAI_VERSION": version,
        }
        self.assertTrue(Path(env["HOME"]).is_relative_to(self.tmp))
        self.assertTrue(Path(env["VASTAI_BIN"]).is_relative_to(self.tmp))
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
        env = {**os.environ, "HOME": str(self.tmp / "home"), "VASTAI_BIN": str(self.tmp / "nonexistent-vastai")}
        result = subprocess.run(["bash", str(SESSION), "bogus"], capture_output=True, text=True, env=env, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)


SHA = "2af343bd96cb8b7a237542b9fa7a186e3643f74f"
OTHER_FINGERPRINT = "SHA256:ConfigFingerprintMustNeverBePrintedAbc12345"

PLAN = {
    "caps": {"max_hourly_usd": 1.25, "max_total_usd": 100.0, "max_runtime_hours": 6},
    "offers": [
        {
            "offer_id": 111, "gpu": {"name": "RTX_5090", "count": 1},
            "host_capacity": {"effective_vcpus": 16},
            "rates": {"total_offer_usd_per_hour_for_requested_storage": 2.0},
            "cost_projection": {"active_period_total_usd_at_max_runtime": 12.0},
            "active_period_estimate_within_caps": False,
        },
        {
            "offer_id": 222, "gpu": {"name": "RTX_5090", "count": 1},
            "host_capacity": {"effective_vcpus": 12},
            "rates": {"total_offer_usd_per_hour_for_requested_storage": 0.55},
            "cost_projection": {"active_period_total_usd_at_max_runtime": 3.3},
            "active_period_estimate_within_caps": True,
        },
    ],
}


class SessionLifecycleHarness(unittest.TestCase):
    """Run session.sh up/down/costs against PATH stubs and a temporary HOME."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.fake = self.tmp / "fake"
        self.fake.mkdir()
        self.home = self.tmp / "home"
        (self.home / ".abacus/vast").mkdir(parents=True)
        self.outputs = self.tmp / "vast-outputs"
        self.log = self.tmp / "calls.log"
        self.log.touch()
        self.config = self.tmp / "instance.json"
        example_cfg = json.loads((ROOT / "infra/vast/instance.example.json").read_text(encoding="utf-8"))
        example_cfg["source_sha"] = SHA
        example_cfg["operator_ssh_key_fingerprint"] = OTHER_FINGERPRINT
        example_cfg["rental"]["max_hourly_usd"] = 1.25
        example_cfg["rental"]["max_total_usd"] = 100.0
        example_cfg["rental"]["max_runtime_hours"] = 6
        self.config.write_text(json.dumps(example_cfg), encoding="utf-8")
        (self.fake / "plan.json").write_text(json.dumps(PLAN), encoding="utf-8")
        self.set_status("running", hourly=0.55)
        log = f'echo "${{0##*/}} $*" >> "{self.log}"'
        fake = self.fake
        stub(self.bin, "manage", log + f"""
case "$1" in
  plan) cat "{fake}/plan.json" ;;
  status) [[ -f "{fake}/status.json" ]] || {{ echo 'no reconciled private instance identity is available' >&2; exit 2; }}
          if [[ -f "{fake}/stop_poll_count" ]]; then
            n=$(cat "{fake}/stop_poll_count")
            if [[ $n -gt 0 ]]; then
              echo $((n-1)) > "{fake}/stop_poll_count"
            else
              sed 's/"running"/"stopped"/g' "{fake}/status.json"
              exit 0
            fi
          fi
          cat "{fake}/status.json" ;;
  create) echo '{{"action": "create", "instance_id": 123}}' ;;
  start) [[ -f "{fake}/start_fails" ]] && {{ echo 'start failed' >&2; exit 1; }}; echo '{{"action": "start"}}' ;;
  stop) if [[ -f "{fake}/stop_fail_count" ]]; then
          n=$(cat "{fake}/stop_fail_count")
          if [[ $n -gt 0 ]]; then
            echo $((n-1)) > "{fake}/stop_fail_count"
            echo 'stop transiently failed' >&2
            exit 2
          fi
          echo '{{"action": "stop", "actual_status": "stopped"}}'
          exit 0
        fi
        [[ -f "{fake}/stop_stays_running" || -f "{fake}/stop_poll_count" ]] && {{ echo 'stop still pending' >&2; exit 2; }}
        echo '{{"action": "stop", "actual_status": "stopped"}}' ;;
  *) echo '{{"action": "'"$1"'"}}' ;;
esac""")
        stub(self.bin, "vastai", log + "\necho ssh://root@203.0.113.7:2222")
        (fake / "fake_head_sha").write_text(SHA + "\n", encoding="utf-8")
        (fake / "fake_head_tree").write_text("2" * 40 + "\n", encoding="utf-8")
        stub(self.bin, "git", log + """
if [[ "${VM_SIDE:-0}" == 1 && "$*" == *"fetch"*"origin"* ]]; then
  echo "fatal: could not read Username for 'https://github.com': No such device or address" >&2
  exit 128
fi
if [[ "$*" == *"merge-base --is-ancestor"* ]]; then
  [[ -f "%(f)s/not_on_main" ]] && exit 1
  exit 0
fi
if [[ "$*" == *"rev-parse HEAD^{tree}"* ]]; then
  cat "%(f)s/fake_head_tree"
  exit 0
fi
if [[ "$*" == *"rev-parse HEAD"* ]]; then
  cat "%(f)s/fake_head_sha"
  exit 0
fi
[[ "$*" == *"cat-file -e"* && -f "%(f)s/no_commit" ]] && exit 1
exit 0""" % {"f": fake})
        stub(self.bin, "sleep", log + "\nexit 0")
        summary = (
            "import os,sys\n"
            "n=b=0\n"
            "for r,_,fs in os.walk(sys.argv[-1]):\n"
            "    for f in fs:\n"
            "        n+=1; b+=os.path.getsize(os.path.join(r,f))\n"
            "print(n,b)\n"
        )
        (fake / "summary.py").write_text(summary, encoding="utf-8")
        (fake / "remote_home").mkdir(parents=True, exist_ok=True)
        stub(self.bin, "ssh", log + r"""
inp="%(f)s/stdin.$$.$RANDOM"; cat > "$inp" 2>/dev/null || true
if [[ "$*" == *"abacus/provenance/"* && "$*" == *"sha256sum"* ]]; then
  rm -f "$inp"
  prov_file="$(echo "${@: -1}" | sed -n 's#.*abacus/provenance/\([0-9a-f]\{40,64\}\)\.json.*#\1#p')"
  p="%(f)s/remote_home/abacus/provenance/${prov_file}.json"
  if [[ -n "$prov_file" && -f "$p" ]]; then
    printf '%%s  ./provenance.json\n' "$(sha256sum "$p" | awk '{print $1}')"
  fi
  exit 0
fi
if [[ "$*" == *"sha256sum"* ]]; then
  rm -f "$inp"
  name="$(echo "${@: -1}" | sed -n 's#.*abacus/outputs/\([^"'"'"' /]*\).*#\1#p')"
  (cd "%(f)s/remote/$name" && find . -type f ! -name VERIFIED -exec sha256sum {} + | LC_ALL=C sort -k 2)
  exit $?
fi
if [[ "$*" == *"python3 -"* ]]; then
  rm -f "$inp"
  name="$(basename "$(echo "${@: -1}" | tr -d '"')")"
  exec python3 "%(f)s/summary.py" "%(f)s/remote/$name"
fi
if [[ "$*" == *"bash -s --"* ]] && grep -q "HEAD SHA mismatch" "$inp" 2>/dev/null; then
  args=()
  seen=0
  for tok in "$@"; do
    if (( seen )); then args+=("$tok"); elif [[ "$tok" == "--" ]]; then seen=1; fi
  done
  VM_SIDE=1 HOME="%(f)s/remote_home" bash "$inp" "${args[@]}"
  exit $?
fi
if [[ "$*" == *" true" && -f "%(f)s/ssh_hang" ]]; then /bin/sleep 30; fi
if [[ "$*" == *" true" && -s "%(f)s/ssh_fail" ]]; then
  n=$(cat "%(f)s/ssh_fail"); echo $((n-1)) > "%(f)s/ssh_fail"; [[ $n -gt 0 ]] && exit 255
fi
exit 0""" % {"f": fake})
        stub(self.bin, "scp", log + r"""
dest="${@: -1}"
if [[ "$*" == *"abacus/provenance/"* ]]; then
  prov_file="$(echo "$*" | sed -n 's#.*abacus/provenance/\([0-9a-f]\{40,64\}\)\.json.*#\1#p')"
  cp "%(f)s/remote_home/abacus/provenance/${prov_file}.json" "$dest"
  exit $?
fi
if [[ "$*" == *"abacus/outputs/"* ]]; then
  name="$(echo "$*" | sed 's/.*abacus.outputs.\([^ ]*\) .*/\1/')"
  printf '%%s\n' "$dest" > "%(f)s/scp_dest_seen"
  cp -R "%(f)s/remote/$name" "$dest/"
  if [[ -f "%(f)s/scp_kill_parent" ]]; then
    kill -9 "$PPID"
    exit 137
  fi
  if [[ -f "%(f)s/scp_fail_partial" ]]; then
    exit 1
  fi
  [[ -f "%(f)s/scp_drop" ]] && find "$dest/$name" -type f | head -1 | xargs rm -f
  if [[ -f "%(f)s/scp_corrupt" ]]; then
    target="$(find "$dest/$name" -type f | LC_ALL=C sort | head -1)"
    python3 -c 'import sys; p=sys.argv[1]; d=bytearray(open(p,"rb").read()); d[0]^=1; open(p,"wb").write(d)' "$target"
  fi
else
  for tok in "$@"; do
    case "$tok" in
      *abacus-instance.json) cp "$tok" "%(f)s/remote_home/abacus-instance.json" 2>/dev/null || true ;;
      *abacus-src.bundle) cp "$tok" "%(f)s/remote_home/abacus-src.bundle" 2>/dev/null || true ;;
    esac
  done
fi
exit 0""" % {"f": fake})

    def set_status(self, actual: str, hourly: float = 0.55, spend: float = 1.1, warning: str | None = None) -> None:
        (self.fake / "status.json").write_text(json.dumps({
            "action": "status", "instance_id": 123, "label": "abacus-gpu", "actual_status": actual,
            "listed_hourly_usd": hourly,
            "cost_visibility": {"elapsed_hours": 2.0, "estimated_spend_usd": spend, "warning": warning},
        }), encoding="utf-8")

    def write_state(self, status: str, instance_id: int | None = 123) -> None:
        (self.home / ".abacus/vast/vast-instance.json").write_text(
            json.dumps({"status": status, "instance_id": instance_id}), encoding="utf-8"
        )

    def remote_run(self, name: str, files: dict[str, str]) -> None:
        for relative, text in files.items():
            target = self.fake / "remote" / name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")

    def session(
        self,
        *arguments: str,
        stdin: str = "",
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.home),
            "ABACUS_VAST_MANAGE": str(self.bin / "manage"),
            "ABACUS_VAST_CONFIG": str(self.config),
            "ABACUS_VAST_OUTPUTS": str(self.outputs),
            "ABACUS_VAST_SSH_INTERVAL": "0",
            "ABACUS_VAST_SSH_ATTEMPTS": "3",
            "ABACUS_VAST_STOP_INTERVAL": "0",
            "ABACUS_VAST_STOP_ATTEMPTS": "3",
            "VASTAI_BIN": str(self.bin / "vastai"),
        }
        if extra_env:
            env.update(extra_env)
        # Guard: never allow a test to reach the operator's real ~/.abacus state or real vastai CLI.
        for key in ("HOME", "ABACUS_VAST_MANAGE", "ABACUS_VAST_CONFIG", "ABACUS_VAST_OUTPUTS", "VASTAI_BIN"):
            self.assertTrue(Path(env[key]).is_relative_to(self.tmp), f"{key}={env[key]} escaped tmpdir")
        return subprocess.run(
            ["bash", str(SESSION), *arguments], input=stdin, capture_output=True, text=True, env=env, check=False
        )

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()

    def called(self, prefix: str) -> list[str]:
        return [line for line in self.calls() if line.startswith(prefix)]

    def assertOrder(self, *needles: str) -> None:
        position = -1
        for needle in needles:
            later = [i for i, line in enumerate(self.calls()) if needle in line and i > position]
            self.assertTrue(later, f"{needle!r} missing or out of order in {self.calls()}")
            position = later[0]


class SessionUpTests(SessionLifecycleHarness):
    def test_fresh_box_runs_the_whole_chain_in_order(self) -> None:
        result = self.session("up", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertOrder(
            "manage plan", "manage create", "vastai ssh-url 123", "ssh -o", "scp ", "ssh -o",
        )
        create = self.called("manage create")[0]
        self.assertIn("--offer-id 222", create)
        self.assertIn("--acknowledge-manual-runtime", create)
        self.assertIn("--config " + str(self.config), create)
        prep = [c for c in self.calls() if "root@203.0.113.7" in c and "--operator" in c][0]
        self.assertIn("-p 2222", prep)
        self.assertIn("bash -s -- --operator abacus", prep)
        self.assertTrue(any(
            "set -euo pipefail" in p.read_text(encoding="utf-8") or "#!/usr/bin/env bash" in p.read_text(encoding="utf-8")
            for p in self.fake.glob("stdin.*")
        ))
        self.assertTrue(any(
            "abacus@203.0.113.7" in c and "-P 2222" in c and ".bundle" in c for c in self.called("scp")
        ))
        self.assertTrue(any("instance.json" in c for c in self.called("scp")))
        remote = "\n".join(p.read_text(encoding="utf-8") for p in self.fake.glob("stdin.*"))
        self.assertTrue(any(
            "abacus@203.0.113.7" in c and SHA in c and "https://github.com/jsogarro/abacus.git" in c
            for c in self.called("ssh")
        ))
        self.assertIn("rm -f", remote)
        self.assertTrue(any(
            'setup.sh --root "$HOME/abacus"' in p.read_text(encoding="utf-8") for p in self.fake.glob("stdin.*")
        ))
        self.assertIn("-N -L", result.stdout)
        self.assertIn("JupyterLab has no time limit", result.stdout)
        self.assertIn("serve_notebook.py", result.stdout)

    def test_prints_cost_and_caps_before_create_and_never_the_config(self) -> None:
        result = self.session("up", "--yes")
        self.assertIn("0.55", result.stdout)
        self.assertIn("1.25", result.stdout)
        self.assertIn("100", result.stdout)
        self.assertNotIn(OTHER_FINGERPRINT, result.stdout + result.stderr)

    def test_declining_the_prompt_creates_nothing(self) -> None:
        result = self.session("up", stdin="n\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage create"), [])

    def test_accepting_the_prompt_creates(self) -> None:
        result = self.session("up", stdin="y\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.called("manage create")), 1)

    def test_explicit_offer_id_is_used(self) -> None:
        self.session("up", "--yes", "--offer-id", "111")
        self.assertIn("--offer-id 111", self.called("manage create")[0])

    def test_unknown_offer_id_is_refused_before_paying(self) -> None:
        result = self.session("up", "--yes", "--offer-id", "999")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage create"), [])

    def test_missing_source_commit_is_refused_before_paying(self) -> None:
        (self.fake / "no_commit").touch()
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(SHA, result.stderr)
        self.assertEqual(self.called("manage create"), [])

    def test_malformed_source_sha_is_refused(self) -> None:
        self.config.write_text(json.dumps({"source_sha": "abc; reboot", "rental": {}}), encoding="utf-8")
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([c for c in self.calls() if not c.startswith("git ")], [])

    def test_running_instance_is_reused_not_recreated(self) -> None:
        self.write_state("ready")
        result = self.session("up", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.called("manage create"), [])
        self.assertEqual(self.called("manage plan"), [])
        self.assertEqual(self.called("manage start"), [])
        self.assertTrue(self.called("scp"))

    def test_stopped_instance_is_started_with_acknowledgements(self) -> None:
        self.write_state("stopped")
        self.set_status("stopped")
        result = self.session("up", "--yes", "--budget-reviewed")
        self.assertEqual(result.returncode, 0, result.stderr)
        start = self.called("manage start")[0]
        self.assertIn("--acknowledge-manual-runtime", start)
        self.assertIn("--confirm-remaining-budget-reviewed", start)
        self.assertEqual(self.called("manage create"), [])
        self.assertIn("0.55", result.stdout)

    def test_yes_alone_never_confirms_the_budget_review_for_a_restart(self) -> None:
        self.write_state("stopped")
        self.set_status("stopped", spend=37.5)
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage start"), [])
        self.assertIn("62.5", result.stdout)  # remaining under max_total_usd, shown before asking
        self.assertIn("--budget-reviewed", result.stderr)

    def test_interactive_budget_review_passes_the_flag_only_after_a_yes(self) -> None:
        self.write_state("stopped")
        self.set_status("stopped", spend=37.5)
        declined = self.session("up", stdin="y\nn\n")
        self.assertNotEqual(declined.returncode, 0)
        self.assertEqual(self.called("manage start"), [])
        accepted = self.session("up", stdin="y\ny\n")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn("--confirm-remaining-budget-reviewed", self.called("manage start")[0])
        self.assertIn("62.5", accepted.stdout)

    def test_stop_requested_state_is_reconciled_before_start(self) -> None:
        self.write_state("stop_requested")
        self.set_status("stopped")
        self.session("up", "--yes", "--budget-reviewed")
        self.assertOrder("manage reconcile", "manage start")

    def test_reusing_a_running_box_past_its_deadline_needs_a_review(self) -> None:
        self.write_state("ready")
        self.set_status("running", warning="runtime deadline exceeded; stop the instance")
        refused = self.session("up", "--yes")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("runtime deadline exceeded", refused.stdout + refused.stderr)
        self.assertEqual(self.called("scp"), [])
        allowed = self.session("up", "--yes", "--budget-reviewed")
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertTrue(self.called("scp"))

    def test_failure_after_the_rent_names_the_billing_instance_and_how_to_end_it(self) -> None:
        (self.fake / "ssh_fail").write_text("99", encoding="utf-8")
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Instance 123 may still be billing", result.stderr)
        self.assertIn("session.sh down", result.stderr)
        self.assertIn("--destroy --no-outputs", result.stderr)

    def test_failed_restart_names_the_box(self) -> None:
        self.write_state("stopped")
        self.set_status("stopped")
        (self.fake / "start_fails").touch()
        result = self.session("up", "--yes", "--budget-reviewed")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Instance 123 may still be billing", result.stderr)

    def test_failure_after_reusing_a_running_box_names_it(self) -> None:
        self.write_state("ready")
        (self.fake / "ssh_fail").write_text("99", encoding="utf-8")
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Instance 123 may still be billing", result.stderr)

    def test_signals_after_the_rent_still_name_the_billing_box(self) -> None:
        import signal
        import time
        (self.fake / "ssh_hang").touch()
        for sig, code in ((signal.SIGTERM, 143), (signal.SIGINT, 130), (signal.SIGHUP, 129)):
            with self.subTest(signal=sig.name):
                self.log.write_text("", encoding="utf-8")
                env = {
                    "PATH": f"{self.bin}:{os.environ['PATH']}", "HOME": str(self.home),
                    "ABACUS_VAST_MANAGE": str(self.bin / "manage"), "ABACUS_VAST_CONFIG": str(self.config),
                    "ABACUS_VAST_OUTPUTS": str(self.outputs), "ABACUS_VAST_SSH_INTERVAL": "0",
                    "ABACUS_VAST_SSH_ATTEMPTS": "3", "VASTAI_BIN": str(self.bin / "vastai"),
                }
                proc = subprocess.Popen(["bash", str(SESSION), "up", "--yes"], env=env, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline and not any(" true" in c for c in self.called("ssh")):
                    time.sleep(0.05)
                self.assertTrue(any(" true" in c for c in self.called("ssh")), "never reached the SSH wait")
                os.killpg(proc.pid, sig)
                _, stderr = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, code)
                self.assertIn("Instance 123 may still be billing", stderr)

    def test_failure_before_any_rent_does_not_claim_a_billing_instance(self) -> None:
        result = self.session("up", "--yes", "--offer-id", "999")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("still billing", result.stderr)

    def test_successful_up_prints_no_billing_warning(self) -> None:
        result = self.session("up", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("still billing", result.stderr)

    def test_unresolved_create_is_not_repeated(self) -> None:
        self.write_state("create_uncertain", instance_id=None)
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reconcile", result.stderr)
        self.assertEqual(self.called("manage create"), [])

    def test_waits_for_ssh_then_continues(self) -> None:
        self.write_state("ready")
        (self.fake / "ssh_fail").write_text("2", encoding="utf-8")
        result = self.session("up", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len([c for c in self.called("ssh") if c.endswith(" true")]), 3)

    def test_gives_up_when_ssh_never_comes_up(self) -> None:
        self.write_state("ready")
        (self.fake / "ssh_fail").write_text("99", encoding="utf-8")
        result = self.session("up", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("scp"), [])


class SessionDownTests(SessionLifecycleHarness):
    def setUp(self) -> None:
        super().setUp()
        self.write_state("ready")
        self.remote_run("run-1", {"timing.json": "{}", "nb/out.ipynb": "x" * 50})

    def test_plain_down_stops_and_prints_status(self) -> None:
        result = self.session("down")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.called("manage stop")), 1)
        self.assertEqual(self.called("manage destroy"), [])
        self.assertEqual(self.called("scp"), [])
        self.assertTrue(self.called("manage status"))
        self.assertIn("storage", result.stdout.lower())

    def test_run_is_copied_and_verified_before_stop(self) -> None:
        result = self.session("down", "--run", "run-1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.outputs / "run-1/timing.json").is_file())
        self.assertOrder("scp ", "manage stop")

    def test_size_mismatch_blocks_everything_destructive(self) -> None:
        (self.fake / "scp_drop").touch()
        result = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage stop"), [])
        self.assertEqual(self.called("manage destroy"), [])

    def test_destroy_needs_outputs_or_explicit_nothing_to_keep(self) -> None:
        result = self.session("down", "--destroy", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])
        self.assertEqual(self.called("manage stop"), [])

    def test_destroy_after_verified_outputs(self) -> None:
        result = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        destroy = self.called("manage destroy")[0]
        self.assertIn("--instance-id 123", destroy)
        self.assertIn("--ack-data-loss", destroy)
        self.assertOrder("scp ", "manage destroy")

    def test_destroy_with_nothing_to_keep(self) -> None:
        result = self.session("down", "--destroy", "--no-outputs", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.called("manage destroy")), 1)
        self.assertEqual(self.called("scp"), [])

    def test_destroy_prompt_declined_destroys_nothing(self) -> None:
        result = self.session("down", "--destroy", "--no-outputs", stdin="n\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])

    def test_stopped_box_cannot_be_copied_from(self) -> None:
        self.set_status("stopped")
        result = self.session("down", "--run", "run-1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("up", result.stderr)
        self.assertEqual(self.called("scp"), [])

    def test_unsafe_run_name_is_refused(self) -> None:
        for name in ("../x", "a b", "-r", "a;b"):
            result = self.session("down", "--run", name)
            self.assertNotEqual(result.returncode, 0, name)
        self.assertEqual(self.called("scp"), [])

    def test_existing_local_copy_is_not_overwritten(self) -> None:
        (self.outputs / "run-1").mkdir(parents=True)
        result = self.session("down", "--run", "run-1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage stop"), [])

    def test_empty_remote_run_is_refused(self) -> None:
        (self.fake / "remote/empty").mkdir(parents=True)
        result = self.session("down", "--run", "empty")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.called("manage stop"), [])


class SessionFetchTests(SessionLifecycleHarness):
    def setUp(self) -> None:
        super().setUp()
        self.write_state("ready")
        self.remote_run("run-1", {"timing.json": "{}", "nb/out.ipynb": "x" * 50})

    def test_fetch_copies_and_verifies_without_stopping(self) -> None:
        result = self.session("fetch", "--run", "run-1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.outputs / "run-1/nb/out.ipynb").is_file())
        self.assertIn("verified", result.stdout)
        self.assertEqual(self.called("manage stop"), [])
        self.assertEqual(self.called("manage destroy"), [])

    def test_fetch_size_mismatch_fails(self) -> None:
        (self.fake / "scp_drop").touch()
        result = self.session("fetch", "--run", "run-1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.outputs / "run-1").exists())

    def test_fetch_needs_a_safe_run_name(self) -> None:
        for arguments in ((), ("--run",), ("--run", "../x")):
            result = self.session("fetch", *arguments)
            self.assertNotEqual(result.returncode, 0, arguments)
        self.assertEqual(self.called("scp"), [])


class SessionCostsTests(SessionLifecycleHarness):
    def test_summarises_spend_caps_and_remaining_budget(self) -> None:
        self.write_state("ready")
        self.set_status("running", hourly=0.55, spend=1.1)
        result = self.session("costs")
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("123", "running", "2.0", "1.1", "0.55", "1.25", "100", "98.9"):
            self.assertIn(expected, result.stdout)
        self.assertIn("storage", result.stdout.lower())

    def test_reports_when_no_instance_is_recorded(self) -> None:
        (self.fake / "status.json").unlink()
        result = self.session("costs")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no reconciled private instance", result.stderr)


class SessionPerBoxCapsAndSha256Tests(SessionLifecycleHarness):
    def setUp(self) -> None:
        super().setUp()
        self.remote_run("run-1", {"timing.json": "{}", "nb/out.ipynb": "x" * 50})

    def write_box_state(self, box: str, status: str, instance_id: int) -> None:
        (self.home / f".abacus/vast/{box}.json").write_text(
            json.dumps({"status": status, "instance_id": instance_id}), encoding="utf-8"
        )

    def test_fetch_writes_verified_marker_with_sha256_manifest(self) -> None:
        self.write_state("ready")
        result = self.session("fetch", "--run", "run-1")
        self.assertEqual(result.returncode, 0, result.stderr)
        verified = self.outputs / "run-1/VERIFIED"
        self.assertTrue(verified.is_file())
        text = verified.read_text(encoding="utf-8")
        self.assertIn("# instance_id=123", text)
        self.assertIn("# run=run-1", text)
        self.assertIn("./timing.json", text)
        self.assertIn("./nb/out.ipynb", text)
        self.assertRegex(text, r"(?m)^[0-9a-f]{64}  \./timing\.json$")

    def test_fetch_sha256_mismatch_with_same_byte_size_fails_and_writes_no_verified(self) -> None:
        self.write_state("ready")
        (self.fake / "scp_corrupt").touch()
        result = self.session("fetch", "--run", "run-1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.outputs / "run-1/VERIFIED").exists())
        self.assertFalse((self.outputs / "run-1").exists())

    def test_down_destroy_blocks_on_sha256_mismatch_and_writes_no_verified(self) -> None:
        self.write_state("ready")
        (self.fake / "scp_corrupt").touch()
        result = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.outputs / "run-1/VERIFIED").exists())
        self.assertEqual(self.called("manage destroy"), [])
        self.assertEqual(self.called("manage stop"), [])

    def test_box_forwards_flag_and_isolates_state_and_outputs(self) -> None:
        self.write_box_state("head", "ready", 101)
        self.write_box_state("spare", "stopped", 202)
        result = self.session("fetch", "--box", "head", "--run", "run-1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.outputs / "head/run-1/VERIFIED").is_file())
        self.assertFalse((self.outputs / "spare/run-1").exists())
        self.assertTrue(any("--box head" in c for c in self.called("manage status")))
        self.assertTrue(any("ssh-url 101" in c for c in self.called("vastai")))

        self.log.write_text("", encoding="utf-8")
        down_res = self.session("down", "--box", "head", "--destroy", "--run", "run-2", "--yes")
        # run-2 doesn't exist remotely so let's seed it and re-test
        self.assertNotEqual(down_res.returncode, 0)
        self.remote_run("run-2", {"timing.json": "{}"})
        self.log.write_text("", encoding="utf-8")
        down_ok = self.session("down", "--box", "head", "--destroy", "--run", "run-2", "--yes")
        self.assertEqual(down_ok.returncode, 0, down_ok.stderr)
        destroy = self.called("manage destroy")[0]
        self.assertIn("--box head", destroy)
        self.assertIn("--instance-id 101", destroy)
        self.assertIn("--ack-data-loss", destroy)
        self.assertIn("--run run-2", destroy)
        self.assertIn(f"--output-dir {self.outputs}/head/run-2", destroy)

    def test_state_file_forwarded_and_caps_flags_forwarded(self) -> None:
        custom_state = self.tmp / "custom-box.json"
        result = self.session(
            "up", "--yes", "--state-file", str(custom_state),
            "--max-hourly-usd", "12", "--max-total-usd", "300",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan_call = self.called("manage plan")[0]
        create_call = self.called("manage create")[0]
        for call in (plan_call, create_call):
            self.assertIn(f"--state-file {custom_state}", call)
            self.assertIn("--max-hourly-usd 12", call)
            self.assertIn("--max-total-usd 300", call)

    def test_session_none_cap_requires_no_price_ceiling_and_logs_when_set(self) -> None:
        refused = self.session("up", "--yes", "--max-hourly-usd", "none")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("--no-price-ceiling", refused.stderr)
        self.assertEqual(self.called("manage create"), [])

        allowed = self.session(
            "up", "--yes", "--max-hourly-usd", "none", "--max-total-usd", "none", "--no-price-ceiling",
        )
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn("--no-price-ceiling", allowed.stdout + allowed.stderr)
        self.assertIn("--no-price-ceiling", self.called("manage create")[0])

    def test_up_refuses_config_that_vm_setup_would_reject_before_renting(self) -> None:
        base_cfg = json.loads(self.config.read_text(encoding="utf-8"))
        cases = (
            ("hourly_over_5", {"max_hourly_usd": 12.0}, ("--max-hourly-usd", "15", "--max-total-usd", "300")),
            ("total_over_100", {"max_total_usd": 300.0}, ("--max-hourly-usd", "15", "--max-total-usd", "400")),
            ("hourly_null", {"max_hourly_usd": None}, ("--max-hourly-usd", "none", "--no-price-ceiling")),
            ("total_null", {"max_total_usd": None}, ("--max-total-usd", "none", "--no-price-ceiling")),
        )
        for label, rental_patch, flags in cases:
            with self.subTest(case=label):
                cfg = json.loads(json.dumps(base_cfg))
                cfg["rental"].update(rental_patch)
                self.config.write_text(json.dumps(cfg), encoding="utf-8")
                self.log.write_text("", encoding="utf-8")
                refused = self.session("up", "--yes", *flags)
                self.assertNotEqual(refused.returncode, 0, (label, refused.stdout, refused.stderr))
                self.assertIn("setup/preflight", refused.stderr)
                self.assertEqual(self.called("manage create"), [])
                self.assertEqual(self.called("manage plan"), [])

        # Restoring instance.json within default ceilings lets per-run override flags proceed to create.
        self.config.write_text(json.dumps(base_cfg), encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        ok = self.session("up", "--yes", "--max-hourly-usd", "15", "--max-total-usd", "300")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(len(self.called("manage create")), 1)

    def test_down_destroy_no_outputs_passes_force_unverified(self) -> None:
        self.write_state("ready")
        result = self.session("down", "--destroy", "--no-outputs", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        destroy = self.called("manage destroy")[0]
        self.assertIn("--ack-data-loss", destroy)
        self.assertIn("--force-unverified", destroy)


class SessionSourceVerificationTests(SessionLifecycleHarness):
    EXPECTED_TREE = "2" * 40

    def setUp(self) -> None:
        super().setUp()
        self.write_state("ready")

    def test_happy_path_verifies_sha_and_main_ancestry_exports_env_and_writes_provenance(self) -> None:
        result = self.session("up", "--yes", "--run", "v21-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        git_calls = self.called("git")
        self.assertTrue(any("rev-parse HEAD" in c for c in git_calls), git_calls)
        self.assertTrue(any(f"merge-base --is-ancestor {SHA} origin/main" in c for c in git_calls), git_calls)
        self.assertTrue(any("rev-parse HEAD^{tree}" in c for c in git_calls), git_calls)

        remote_scripts = "\n".join(p.read_text(encoding="utf-8") for p in self.fake.glob("stdin.*"))
        self.assertIn("ABACUS_SOURCE_SHA", remote_scripts)
        self.assertIn("ABACUS_SOURCE_TREE", remote_scripts)
        self.assertTrue(any(
            SHA in c and self.EXPECTED_TREE in c for c in self.called("ssh")
        ))

        prov_path = self.fake / f"remote_home/abacus/provenance/{SHA}.json"
        self.assertTrue(prov_path.is_file(), f"missing {prov_path}")
        self.assertFalse((self.fake / "remote_home/abacus/outputs/v21-run").exists())
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertEqual(prov["ABACUS_SOURCE_SHA"], SHA)
        self.assertEqual(prov["ABACUS_SOURCE_TREE"], self.EXPECTED_TREE)

    def test_up_writes_provenance_outside_outputs_and_fetch_copies_it_into_run_dir(self) -> None:
        # Neither `up --yes` nor `up --yes --run X` may pre-create outputs/<run> or outputs/stage.
        ok = self.session("up", "--yes")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        prov_path = self.fake / f"remote_home/abacus/provenance/{SHA}.json"
        self.assertTrue(prov_path.is_file(), f"missing {prov_path}")
        self.assertFalse((self.fake / "remote_home/abacus/outputs").exists())

        # Subsequent headless run writes outputs/v21-run; fetch --run v21-run copies provenance.json too.
        self.remote_run("v21-run", {"timing.json": json.dumps({"source_sha": SHA}), "nb/out.ipynb": "ok"})
        fetched = self.session("fetch", "--run", "v21-run")
        self.assertEqual(fetched.returncode, 0, fetched.stderr)
        local_prov = self.outputs / "v21-run/provenance.json"
        self.assertTrue(local_prov.is_file(), f"missing {local_prov}")
        prov = json.loads(local_prov.read_text(encoding="utf-8"))
        self.assertEqual(prov["ABACUS_SOURCE_SHA"], SHA)
        self.assertEqual(prov["ABACUS_SOURCE_TREE"], self.EXPECTED_TREE)
        verified_text = (self.outputs / "v21-run/VERIFIED").read_text(encoding="utf-8")
        self.assertIn("./provenance.json", verified_text)
        self.assertNotIn("provenance: missing", verified_text)

    def test_fetch_warns_and_marks_provenance_missing_when_vm_provenance_absent(self) -> None:
        # timing.json names SHA, but ~/abacus/provenance/<SHA>.json does not exist on the VM.
        self.remote_run("v21-noprov", {"timing.json": json.dumps({"source_sha": SHA}), "nb/out.ipynb": "ok"})
        fetched = self.session("fetch", "--run", "v21-noprov")
        self.assertEqual(fetched.returncode, 0, fetched.stderr)
        self.assertIn("warning", fetched.stderr.lower())
        self.assertIn("provenance", fetched.stderr.lower())
        self.assertFalse((self.outputs / "v21-noprov/provenance.json").exists())
        verified_text = (self.outputs / "v21-noprov/VERIFIED").read_text(encoding="utf-8")
        self.assertIn("provenance: missing", verified_text)

        # Already-verified skip in down --destroy --run still accepts a VERIFIED manifest with provenance: missing.
        self.log.write_text("", encoding="utf-8")
        destroyed = self.session("down", "--destroy", "--run", "v21-noprov", "--yes")
        self.assertEqual(destroyed.returncode, 0, destroyed.stderr)
        self.assertEqual(self.called("scp"), [])
        self.assertEqual(len(self.called("manage destroy")), 1)

    def test_fetch_never_falls_back_to_config_sha_and_accepts_run_log_source_sha(self) -> None:
        # Stage provenance for SHA on the VM (as `up` does).
        prov_dir = self.fake / "remote_home/abacus/provenance"
        prov_dir.mkdir(parents=True, exist_ok=True)
        (prov_dir / f"{SHA}.json").write_text(
            json.dumps({"ABACUS_SOURCE_SHA": SHA, "ABACUS_SOURCE_TREE": self.EXPECTED_TREE}) + "\n",
            encoding="utf-8",
        )

        # Case A: neither timing.json nor run.log records a source SHA. Even though $CONFIG has SHA
        # and provenance/<SHA>.json exists on the VM, fetch must NOT fall back to $CONFIG.
        self.remote_run("no-timing", {"nb/out.ipynb": "ok"})
        self.log.write_text("", encoding="utf-8")
        no_timing = self.session("fetch", "--run", "no-timing")
        self.assertEqual(no_timing.returncode, 0, no_timing.stderr)
        self.assertIn("warning", no_timing.stderr.lower())
        self.assertIn("provenance", no_timing.stderr.lower())
        self.assertFalse((self.outputs / "no-timing/provenance.json").exists())
        self.assertFalse(any("abacus/provenance/" in c for c in self.called("scp")))
        self.assertIn("provenance: missing", (self.outputs / "no-timing/VERIFIED").read_text(encoding="utf-8"))

        # Case B: no timing.json, but run.log records ABACUS_SOURCE_SHA=SHA while $CONFIG was rewritten
        # to a different SHA (e.g. by autofix). Fetch must use run.log's SHA, not $CONFIG's.
        cfg_data = json.loads(self.config.read_text(encoding="utf-8"))
        cfg_data["source_sha"] = "9" * 40
        self.config.write_text(json.dumps(cfg_data), encoding="utf-8")
        self.remote_run("from-runlog", {"run.log": f"ABACUS_SOURCE_SHA={SHA}\nrunning\n", "nb/out.ipynb": "ok"})
        self.log.write_text("", encoding="utf-8")
        from_log = self.session("fetch", "--run", "from-runlog")
        self.assertEqual(from_log.returncode, 0, from_log.stderr)
        local_prov = self.outputs / "from-runlog/provenance.json"
        self.assertTrue(local_prov.is_file(), f"missing {local_prov}")
        self.assertEqual(json.loads(local_prov.read_text(encoding="utf-8"))["ABACUS_SOURCE_SHA"], SHA)
        verified_log = (self.outputs / "from-runlog/VERIFIED").read_text(encoding="utf-8")
        self.assertIn("./provenance.json", verified_log)
        self.assertNotIn("provenance: missing", verified_log)

    def test_wrong_head_sha_aborts_before_container_starts(self) -> None:
        (self.fake / "fake_head_sha").write_text("9" * 40 + "\n", encoding="utf-8")
        result = self.session("up", "--yes", "--run", "v21-run")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HEAD SHA mismatch", result.stderr)
        self.assertFalse(any(
            'bash scripts/vast/setup.sh --root "$HOME/abacus"' in p.read_text(encoding="utf-8")
            for p in self.fake.glob("stdin.*")
        ))
        self.assertFalse((self.fake / f"remote_home/abacus/provenance/{SHA}.json").exists())

    def test_commit_not_on_main_aborts_before_container_starts(self) -> None:
        (self.fake / "not_on_main").touch()
        result = self.session("up", "--yes", "--run", "v21-run")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("origin/main", result.stderr)
        self.assertFalse(any(
            'bash scripts/vast/setup.sh --root "$HOME/abacus"' in p.read_text(encoding="utf-8")
            for p in self.fake.glob("stdin.*")
        ))
        self.assertFalse((self.fake / f"remote_home/abacus/provenance/{SHA}.json").exists())

    def test_not_on_main_checked_on_operator_before_rent_new_and_vm_never_fetches_origin(self) -> None:
        # Remove ready state so up would otherwise call rent_new -> manage create.
        (self.home / ".abacus/vast/vast-instance.json").unlink()
        (self.fake / "not_on_main").touch()
        refused = self.session("up", "--yes", "--run", "v21-run")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("origin/main", refused.stderr)
        self.assertEqual(self.called("manage create"), [])
        self.assertEqual(self.called("manage plan"), [])

        # On happy path (with VM_SIDE=1 fetch-origin trap armed), up checks origin/main locally before rent_new,
        # always passes --check-credit to manage create, and never runs git fetch origin on the VM.
        (self.fake / "not_on_main").unlink()
        self.log.write_text("", encoding="utf-8")
        ok = self.session("up", "--yes", "--run", "v21-run")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertOrder(
            "git -C",
            f"merge-base --is-ancestor {SHA} origin/main",
            "manage create",
        )
        create_call = self.called("manage create")[0]
        self.assertNotIn("--check-credit", create_call)
        self.assertIn("--planned-hours 6", create_call)

    def test_up_provisional_skips_main_ancestry_marks_provenance_and_warns(self) -> None:
        (self.fake / "not_on_main").touch()
        # Default up still refuses non-main commits.
        refused = self.session("up", "--yes", "--run", "v21-run")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("origin/main", refused.stderr)

        # --provisional skips only origin/main ancestry, prints loud PROVISIONAL, and marks provenance.json.
        self.log.write_text("", encoding="utf-8")
        ok = self.session("up", "--yes", "--provisional", "--run", "v21-autofix1")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("PROVISIONAL", ok.stderr + ok.stdout)
        self.assertFalse(any("merge-base --is-ancestor" in c for c in self.called("git")))
        prov = json.loads((self.fake / f"remote_home/abacus/provenance/{SHA}.json").read_text(encoding="utf-8"))
        self.assertFalse((self.fake / "remote_home/abacus/outputs/v21-autofix1").exists())
        self.assertIs(prov.get("provisional"), True)
        self.assertEqual(prov["ABACUS_SOURCE_SHA"], SHA)
        self.assertEqual(prov["ABACUS_SOURCE_TREE"], self.EXPECTED_TREE)

    def test_up_check_credit_flag_removed_and_stage_ref_is_per_invocation(self) -> None:
        bad = self.session("up", "--yes", "--check-credit")
        self.assertEqual(bad.returncode, 2)

        self.log.write_text("", encoding="utf-8")
        (self.home / ".abacus/vast/head.json").write_text(
            json.dumps({"status": "ready", "instance_id": 101}), encoding="utf-8"
        )
        ok = self.session("up", "--box", "head", "--yes", "--run", "v21-run")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        ref_calls = [c for c in self.called("git") if "update-ref" in c]
        self.assertTrue(ref_calls)
        self.assertRegex(ref_calls[0], r"refs/abacus-vast/stage-head-[0-9]+")

    def test_down_stop_fails_nonzero_when_box_stays_running_and_succeeds_after_polling(self) -> None:
        poll_env = {"ABACUS_VAST_STOP_ATTEMPTS": "4", "ABACUS_VAST_STOP_INTERVAL": "7"}
        (self.fake / "stop_stays_running").touch()
        stuck = self.session("down", extra_env=poll_env)
        self.assertNotEqual(stuck.returncode, 0)
        self.assertIn("123", stuck.stderr)
        # Re-issues stop on every poll cycle (bounded by STOP_ATTEMPTS) and sleeps STOP_INTERVAL between attempts.
        self.assertEqual(len(self.called("manage stop")), 4)
        self.assertEqual(len(self.called("manage reconcile")), 4)
        self.assertEqual(len(self.called("manage status")), 4)
        self.assertEqual(self.called("sleep"), ["sleep 7", "sleep 7", "sleep 7"])

        # If the first stop fails transiently, re-issuing stop on the next poll cycle succeeds.
        (self.fake / "stop_stays_running").unlink()
        (self.fake / "stop_fail_count").write_text("1", encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        recovered = self.session("down", extra_env=poll_env)
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        self.assertEqual(len(self.called("manage stop")), 2)
        self.assertEqual(self.called("sleep"), ["sleep 7"])
        (self.fake / "stop_fail_count").unlink()

        # If status transitions to stopped on a later poll, down succeeds with exact poll sleep count.
        (self.fake / "stop_poll_count").write_text("2", encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        ok = self.session("down", extra_env=poll_env)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(self.called("sleep"), ["sleep 7", "sleep 7"])

    def test_failed_scp_removes_partial_dest_so_retry_succeeds(self) -> None:
        self.remote_run("run-1", {"timing.json": "{}", "nb/out.ipynb": "x" * 50})
        (self.fake / "scp_fail_partial").touch()
        failed = self.session("fetch", "--run", "run-1")
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse((self.outputs / "run-1").exists())

        (self.fake / "scp_fail_partial").unlink()
        retried = self.session("fetch", "--run", "run-1")
        self.assertEqual(retried.returncode, 0, retried.stderr)
        self.assertTrue((self.outputs / "run-1/VERIFIED").is_file())

    def test_fetch_stages_in_temp_sibling_dir_and_renames_only_after_hash_check(self) -> None:
        self.remote_run("run-1", {"timing.json": "{}", "nb/out.ipynb": "x" * 50})
        (self.fake / "scp_kill_parent").touch()
        killed = self.session("fetch", "--run", "run-1")
        self.assertNotEqual(killed.returncode, 0)
        # Even after SIGKILL (no trap cleanup), the final dest dir must never have been created.
        self.assertFalse((self.outputs / "run-1").exists())
        staged_dest = Path((self.fake / "scp_dest_seen").read_text(encoding="utf-8").strip())
        self.assertEqual(staged_dest.parent.resolve(), self.outputs.resolve())
        self.assertNotEqual(staged_dest.resolve(), self.outputs.resolve())

        # Retrying fetch succeeds without any manual cleanup of the final destination.
        (self.fake / "scp_kill_parent").unlink()
        retried = self.session("fetch", "--run", "run-1")
        self.assertEqual(retried.returncode, 0, retried.stderr)
        self.assertTrue((self.outputs / "run-1/VERIFIED").is_file())
        self.assertEqual(list(self.outputs.glob(".run-1.fetching.*")), [staged_dest])

    def test_down_destroy_reuses_already_verified_run_and_rejects_mismatched_verified(self) -> None:
        self.remote_run("run-1", {"timing.json": "{}", "nb/out.ipynb": "x" * 50})
        # Pre-fetch (as watcher would), leaving run-1 with valid VERIFIED for instance 123 + run-1.
        fetched = self.session("fetch", "--run", "run-1")
        self.assertEqual(fetched.returncode, 0, fetched.stderr)
        self.log.write_text("", encoding="utf-8")

        # down --destroy --run run-1 skips scp and proceeds to destroy.
        ok = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(self.called("scp"), [])
        self.assertEqual(len(self.called("manage destroy")), 1)

        # Corrupted local file (same byte size, VERIFIED untouched) must NOT skip copy or destroy.
        nb_file = self.outputs / "run-1/nb/out.ipynb"
        original_bytes = nb_file.read_bytes()
        nb_file.write_bytes(b"y" + original_bytes[1:])
        self.log.write_text("", encoding="utf-8")
        corrupt = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(corrupt.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])
        nb_file.write_bytes(original_bytes)

        # Extra unverified local file must NOT skip copy or destroy.
        extra = self.outputs / "run-1/unverified.txt"
        extra.write_text("rogue", encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        with_extra = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(with_extra.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])
        extra.unlink()

        # Missing verified local file must NOT skip copy or destroy.
        timing = self.outputs / "run-1/timing.json"
        timing_bytes = timing.read_bytes()
        timing.unlink()
        self.log.write_text("", encoding="utf-8")
        missing = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(missing.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])
        timing.write_bytes(timing_bytes)

        # A VERIFIED stamped for a different instance (999) must still be refused.
        (self.outputs / "run-1/VERIFIED").write_text(
            "# instance_id=999\n# run=run-1\n" + "a" * 64 + "  ./timing.json\n",
            encoding="utf-8",
        )
        self.log.write_text("", encoding="utf-8")
        refused = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])

    def test_down_destroy_refuses_when_vm_has_extra_or_changed_file_after_local_verified(self) -> None:
        # Stage provenance and pre-fetch run-1 while only timing.json and nb/out.ipynb exist.
        up_res = self.session("up", "--yes")
        self.assertEqual(up_res.returncode, 0, up_res.stderr)
        self.remote_run("run-1", {"timing.json": json.dumps({"source_sha": SHA}), "nb/out.ipynb": "x" * 50})
        fetched = self.session("fetch", "--run", "run-1")
        self.assertEqual(fetched.returncode, 0, fetched.stderr)
        self.assertTrue((self.outputs / "run-1/provenance.json").is_file())

        # Matching remote + local (including provenance.json) allows skip-copy destroy.
        self.log.write_text("", encoding="utf-8")
        ok = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(self.called("scp"), [])
        self.assertEqual(len(self.called("manage destroy")), 1)

        # Extra remote file written after local VERIFIED -> MUST refuse destroy!
        extra_remote = self.fake / "remote/run-1/new_result.json"
        extra_remote.write_text('{"late": true}\n', encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        refused_extra = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(refused_extra.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])
        extra_remote.unlink()

        # Changed remote file (same byte size) after local VERIFIED -> MUST refuse destroy!
        remote_nb = self.fake / "remote/run-1/nb/out.ipynb"
        orig_remote = remote_nb.read_text(encoding="utf-8")
        remote_nb.write_text("z" + orig_remote[1:], encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        refused_changed = self.session("down", "--destroy", "--run", "run-1", "--yes")
        self.assertNotEqual(refused_changed.returncode, 0)
        self.assertEqual(self.called("manage destroy"), [])
        remote_nb.write_text(orig_remote, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
