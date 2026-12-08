#!/usr/bin/env python3
"""Launch a headless run on the Vast VM and watch it unattended, from the operator's computer.

Every poll re-resolves the VM's SSH address (Vast can change it mid-rental), reads the run's
outputs on the VM, and checks the spend. When the run ends it copies the outputs back
(`session.sh fetch`). A failure is classified and handled within fixed caps:

- infra (CUDA out of memory, a dead kernel, a stalled log, a stopped box): relaunch on the same
  commit, halving ABACUS_6A_WORKERS after an out-of-memory error, restarting a stopped box first;
- code (a traceback): a headless `claude -p` session fixes it test-first on an `autofix/` branch in
  a new worktree and pushes that branch; the box is restaged at the new commit and the run relaunched
  as `<run>-autofix<n>`. Such a run is provisional, never the registered run;
- otherwise, or once a cap or the spend ceiling is reached: halt, leaving the box up.

Each event goes to a Markdown log and a macOS notification. The box is never stopped or destroyed.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VAST_DIR = Path(__file__).resolve().parent
REPO_ROOT = VAST_DIR.parents[1]
CONFIG = Path(os.environ.get("ABACUS_VAST_CONFIG", REPO_ROOT / "infra" / "vast" / "instance.json"))
STATE_FILE = Path.home() / ".abacus" / "vast" / "vast-instance.json"
OPERATOR = os.environ.get("ABACUS_VAST_OPERATOR", "abacus")
ENV_KEY = re.compile(r"ABACUS_6A_[A-Z0-9_]+")
EXTRA_ENV_KEYS = frozenset({"ABACUS_WORKER_GPUS", "ABACUS_MPS_PIPE_PREFIX"})
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}")  # serve_notebook allows 64; we add suffixes
SAFE_BOX_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
FORWARDED_PREFIX = "ABACUS_6A_"
ENV_MAX_HOURLY_USD = "ABACUS_VAST_MAX_HOURLY_USD"
ENV_MAX_TOTAL_USD = "ABACUS_VAST_MAX_TOTAL_USD"
SSH_OPTS = ["-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

INFRA_PATTERNS = (
    "CUDA out of memory", "OutOfMemoryError", "CUDA error: out of memory",
    "DeadKernelError", "Kernel died", "kernel died", "Killed",
    "No space left on device", "unspecified launch failure", "NCCL error",
    "Can't initialize NVML", "NVML",
    "CUDA driver initialization failed",
    "no CUDA-capable device",
    "CUDA unavailable", "CUDA is not available",
    "torch.cuda.is_available() is False",
    "BrokenProcessPool",
    "cudaErrorDevicesUnavailable",
    "nvidia-cuda-mps",
)
OOM_PATTERNS = INFRA_PATTERNS[:3]
UNREACHABLE_LIMIT = 6  # consecutive polls without SSH while the box reports running
CPU_PROGRESS_SECONDS = 60.0  # container CPU time that counts as progress while notebook.log is quiet
HEARTBEAT_MAX_AGE_MINUTES = 10.0
HEARTBEAT_GRACE_MINUTES = 20.0
CREDIT_WARN_HOURS = 3.0
CREDIT_CRIT_HOURS = 1.0
SYNC_EXCLUDES = (".*.tmp", "*.partial")
LIVE_VERIFY_EXCLUDES = ("nvidia-smi.csv", "*.log", "heartbeat.json")
_MANIFEST_LINE = re.compile(r"([0-9a-fA-F]{64}) [ \*](.+)")


def classify(timing: dict[str, Any], tail: str, *, stalled: bool = False) -> str:
    """'success', 'infra', 'code' or 'halt' for a finished attempt.

    A stall the watcher stopped is infra. A run that hit its own deadline halts: relaunching with
    the same limit would hit it again. A traceback with no infra signature is code; so is a
    non-zero exit with nothing recognisable, because a blind retry of an unknown failure only
    spends money.
    """
    if stalled:
        return "infra"
    if timing.get("exit_code") == 0:
        return "success"
    if timing.get("timed_out"):
        return "halt"
    if any(pattern in tail for pattern in INFRA_PATTERNS):
        return "infra"
    return "code"


def is_oom(tail: str) -> bool:
    return any(pattern in tail for pattern in OOM_PATTERNS)


def halved_workers(env: dict[str, str]) -> dict[str, str]:
    workers = int(env.get("ABACUS_6A_WORKERS", "4"))
    return {**env, "ABACUS_6A_WORKERS": str(max(1, workers // 2))}


@dataclass
class Budget:
    """The ceiling is the spend at watch start, one attempt's worst case, and the approved extra,
    never above the config's max_total_usd: session.sh up does not enforce that on a running box."""

    ceiling_usd: float
    attempt_worst_usd: float

    @classmethod
    def start(cls, spend_usd: float, hourly_usd: float, max_hours: float, extra_usd: float,
              total_cap_usd: float | None = None) -> Budget:
        worst = hourly_usd * max_hours
        ceiling = spend_usd + worst + extra_usd
        return cls(ceiling_usd=ceiling if total_cap_usd is None else min(ceiling, total_cap_usd),
                   attempt_worst_usd=worst)

    def allows_another(self, spend_usd: float | None) -> bool:
        """An unknown spend never allows another attempt."""
        return spend_usd is not None and spend_usd + self.attempt_worst_usd <= self.ceiling_usd


@dataclass
class Caps:
    infra_retries: int = 3
    code_fixes: int = 1


@dataclass
class Used:
    infra: int = 0
    fixes: int = 0


def decide(category: str, used: Used, caps: Caps, budget: Budget, spend_usd: float | None) -> str:
    """The next action for a finished attempt: 'finish', 'relaunch', 'fix' or 'halt'."""
    if category == "success":
        return "finish"
    if not budget.allows_another(spend_usd):
        return "halt"
    if category == "infra" and used.infra < caps.infra_retries:
        return "relaunch"
    if category == "code" and used.fixes < caps.code_fixes:
        return "fix"
    return "halt"


def launch_script(run: str, env: dict[str, str], max_hours: float) -> str:
    """The remote shell line that starts serve_notebook detached, so a dropped SSH session does not kill it."""
    settings = " ".join(f"{key}={shlex.quote(value)}" for key, value in sorted(env.items()))
    return (
        f'cd "$HOME/abacus-src" && {settings} nohup setsid python3 scripts/vast/serve_notebook.py '
        f'--root "$HOME/abacus" --execute {shlex.quote(run)} --max-hours {max_hours} '
        f'> "$HOME/{run}.launch.log" 2>&1 < /dev/null &'
    )


# Runs on the VM: one JSON line describing outputs/<run> and whether its processes are alive.
PROBE_PY = r'''import json, os, subprocess, sys, time
run = sys.argv[1]
hb_arg = sys.argv[2] if len(sys.argv) > 2 else ""
base = os.path.expanduser("~/abacus")
d = os.path.join(base, "outputs", run)
out = {"timing": None, "log_size": 0, "tail": "", "heartbeat_age_seconds": None}
hb = os.path.expanduser(hb_arg) if hb_arg else os.path.join(d, "heartbeat.json")
if not os.path.isabs(hb):
    hb = os.path.join(base, hb)
if os.path.isfile(hb):
    out["heartbeat_age_seconds"] = max(0.0, time.time() - os.path.getmtime(hb))
t = os.path.join(d, "timing.json")
if os.path.isfile(t):
    with open(t, encoding="utf-8") as f:
        out["timing"] = json.load(f)
for name in ("notebook.log", "run.log"):
    p = os.path.join(d, name)
    if os.path.isfile(p):
        size = os.path.getsize(p)
        if name == "notebook.log":
            out["log_size"] = size
        with open(p, "rb") as f:
            f.seek(max(0, size - 8000))
            out["tail"] += f.read().decode("utf-8", "replace")
def found(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and bool(result.stdout.strip())
def cpu_seconds():
    try:
        result = subprocess.run(["docker", "top", "abacus-run-" + run, "-eo", "time"],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return 0.0
    total = 0.0
    for line in result.stdout.splitlines()[1:] if result.returncode == 0 else []:
        days, _, clock = line.strip().rpartition("-")
        seconds = 0.0
        for part in clock.split(":"):
            seconds = seconds * 60 + float(part or 0)
        total += seconds + 86400 * float(days or 0)
    return total
out["cpu_seconds"] = cpu_seconds()
out["alive"] = (found(["docker", "ps", "-q", "--filter", "name=^abacus-run-" + run + "$"])
                or found(["pgrep", "-f", "serve_notebook.py .*--execute " + run + " "]))
print(json.dumps(out))
'''


@dataclass
class Probe:
    timing: dict[str, Any] | None
    log_size: int
    tail: str
    alive: bool
    cpu_seconds: float = 0.0  # the run container's CPU time; a long cell writes no log lines
    heartbeat_age_seconds: float | None = None


@dataclass(frozen=True)
class SyncResult:
    ok: bool
    files_checked: int
    missing: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class CreditStatus:
    credit_usd: float
    burn_per_hour_usd: float

    @property
    def hours_left(self) -> float | None:
        if self.burn_per_hour_usd <= 0:
            return None
        return self.credit_usd / self.burn_per_hour_usd


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def parse_user_credit(raw_json: str) -> float | None:
    try:
        value = json.loads(raw_json)
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    return _finite_float(value.get("credit"))


def parse_running_burn(raw_json: str) -> float | None:
    try:
        value = json.loads(raw_json)
    except ValueError:
        return None
    if not isinstance(value, list):
        return None
    total = 0.0
    for item in value:
        if not isinstance(item, dict):
            continue
        status = str(item.get("actual_status") or item.get("cur_state") or "").strip().lower()
        if status != "running":
            continue
        raw_dph = item.get("dph_total")
        if raw_dph is None:
            raw_dph = item.get("dph")
        dph = _finite_float(raw_dph)
        if dph is not None and dph > 0:
            total += dph
    return total


def parse_sha256_manifest(text: str) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _MANIFEST_LINE.fullmatch(line)
        if not match:
            raise ValueError(f"malformed sha256sum line: {line!r}")
        digest, raw_path = match.group(1).lower(), match.group(2)
        manifest[raw_path.removeprefix("./")] = digest
    return manifest


def _verify_excludes(*, live: bool) -> tuple[str, ...]:
    return (*SYNC_EXCLUDES, *LIVE_VERIFY_EXCLUDES) if live else SYNC_EXCLUDES


def _is_sync_excluded(name: str, patterns: tuple[str, ...] = SYNC_EXCLUDES) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def local_sha256_manifest(local_dir: Path, *, live: bool = False) -> dict[str, str]:
    manifest: dict[str, str] = {}
    if not local_dir.is_dir():
        return manifest
    excludes = _verify_excludes(live=live)
    for root, _, filenames in os.walk(local_dir):
        for filename in sorted(filenames):
            if _is_sync_excluded(filename, excludes):
                continue
            path = Path(root) / filename
            if path.is_symlink() or not path.is_file():
                continue
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                while chunk := handle.read(65536):
                    hasher.update(chunk)
            manifest[path.relative_to(local_dir).as_posix()] = hasher.hexdigest()
    return manifest


def compare_manifests(remote: dict[str, str], local: dict[str, str]) -> SyncResult:
    missing = tuple(sorted(path for path in remote if path not in local))
    mismatched = tuple(sorted(path for path, digest in remote.items() if path in local and local[path] != digest))
    return SyncResult(
        ok=not missing and not mismatched,
        files_checked=len(remote),
        missing=missing,
        mismatched=mismatched,
    )


def remote_manifest_command(run: str, *, live: bool = False) -> str:
    excludes = " ".join(f"! -name {shlex.quote(pattern)}" for pattern in _verify_excludes(live=live))
    return (
        f'd="$HOME/abacus/outputs/"{shlex.quote(run)}; '
        f'if [ -d "$d" ]; then cd "$d" && find . -type f {excludes} -exec sha256sum {{}} +; fi'
    )


class Box:
    """The real VM, reached through session.sh, manage.py, vastai and ssh."""

    def __init__(
        self,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        *,
        box: str | None = None,
        max_hourly_usd: str | None = None,
        max_total_usd: str | None = None,
        no_price_ceiling: bool = False,
    ) -> None:
        if box is not None and not SAFE_BOX_LABEL.fullmatch(box):
            raise ValueError("--box must contain 1-63 letters, digits, dots, underscores, or hyphens")
        self.run_cmd = runner
        self.box = box
        self.max_hourly_usd = max_hourly_usd
        self.max_total_usd = max_total_usd
        self.no_price_ceiling = no_price_ceiling
        self.host = ""
        self.port = ""

    def _state_file(self) -> Path:
        return STATE_FILE.parent / f"{self.box}.json" if self.box else STATE_FILE

    def _common_args(self) -> list[str]:
        args: list[str] = []
        if self.box:
            args.extend(["--box", self.box])
        if self.max_hourly_usd is not None:
            args.extend(["--max-hourly-usd", self.max_hourly_usd])
        if self.max_total_usd is not None:
            args.extend(["--max-total-usd", self.max_total_usd])
        if self.no_price_ceiling:
            args.append("--no-price-ceiling")
        return args

    def _ok(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """A hung or missing helper is a failed command, never an exception that ends the watch."""
        try:
            return self.run_cmd(command, check=False, capture_output=True, text=True, **kwargs)
        except (OSError, subprocess.SubprocessError) as error:
            return subprocess.CompletedProcess(command, 255, "", str(error))

    def status(self) -> dict[str, Any]:
        result = self._ok(
            [sys.executable, str(VAST_DIR / "manage.py"), "status", "--config", str(CONFIG), *self._common_args()],
            timeout=120,
        )
        try:
            value = json.loads(result.stdout) if result.returncode == 0 else None
        except ValueError:
            value = None
        if not isinstance(value, dict):
            return {}
        return {
            "actual_status": value.get("actual_status"),
            "spend_usd": (value.get("cost_visibility") or {}).get("estimated_spend_usd"),
            "hourly_usd": value.get("listed_hourly_usd"),
        }

    def resolve(self) -> bool:
        try:
            instance = str(json.loads(self._state_file().read_text(encoding="utf-8"))["instance_id"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        result = self._ok([os.environ.get("VASTAI_BIN", "vastai"), "ssh-url", instance], timeout=60)
        match = re.search(r"ssh://[^@]*@([A-Za-z0-9.-]+):([0-9]+)", result.stdout)
        if result.returncode != 0 or not match:
            return False
        self.host, self.port = match.group(1), match.group(2)
        return True

    def ssh(self, remote: str, *, stdin: str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        command = ["ssh", *SSH_OPTS, "-p", self.port, f"{OPERATOR}@{self.host}", remote]
        return self._ok(command, input=stdin, timeout=timeout)

    def probe(self, run: str, heartbeat_file: str | None = None) -> Probe | None:
        if not self.resolve():
            return None
        command = f"python3 - {shlex.quote(run)}"
        if heartbeat_file:
            command += f" {shlex.quote(heartbeat_file)}"
        result = self.ssh(command, stdin=PROBE_PY)
        try:
            value = json.loads(result.stdout) if result.returncode == 0 else None
            return Probe(
                value["timing"], value["log_size"], value["tail"], value["alive"],
                value["cpu_seconds"], value.get("heartbeat_age_seconds"),
            )
        except (ValueError, KeyError, TypeError):
            return None

    def sync(self, run: str, local_dir: Path, *, live: bool = False) -> SyncResult:
        if not self.resolve():
            return SyncResult(ok=False, files_checked=0, error="could not resolve SSH address")
        local_dir.mkdir(parents=True, exist_ok=True)
        ssh_cmd = " ".join(shlex.quote(arg) for arg in ["ssh", *SSH_OPTS, "-p", self.port])
        rsync_cmd = [os.environ.get("RSYNC_BIN", "rsync"), "-a"]
        for pattern in SYNC_EXCLUDES:
            rsync_cmd.extend(["--exclude", pattern])
        rsync_cmd.extend([
            "-e", ssh_cmd,
            f"{OPERATOR}@{self.host}:abacus/outputs/{run}/",
            f"{local_dir}/",
        ])
        copied = self._ok(rsync_cmd, timeout=600)
        if copied.returncode != 0:
            return SyncResult(ok=False, files_checked=0, error=f"rsync failed (exit {copied.returncode})")
        manifest_out = self.ssh(remote_manifest_command(run, live=live), timeout=300)
        if manifest_out.returncode != 0:
            return SyncResult(ok=False, files_checked=0, error=f"remote sha256sum failed (exit {manifest_out.returncode})")
        try:
            remote_hashes = parse_sha256_manifest(manifest_out.stdout)
            local_hashes = local_sha256_manifest(local_dir, live=live)
        except (OSError, ValueError) as error:
            return SyncResult(ok=False, files_checked=0, error=str(error))
        return compare_manifests(remote_hashes, local_hashes)

    def credit_status(self) -> CreditStatus | None:
        vastai = os.environ.get("VASTAI_BIN", "vastai")
        user = self._ok([vastai, "show", "user", "--raw"], timeout=60)
        if user.returncode != 0:
            return None
        credit = parse_user_credit(user.stdout)
        if credit is None:
            return None
        instances = self._ok([vastai, "show", "instances", "--raw"], timeout=60)
        if instances.returncode != 0:
            return None
        burn = parse_running_burn(instances.stdout)
        if burn is None:
            return None
        return CreditStatus(credit_usd=credit, burn_per_hour_usd=burn)

    def launch(self, run: str, env: dict[str, str], max_hours: float) -> bool:
        return self.resolve() and self.ssh(launch_script(run, env, max_hours)).returncode == 0

    def stop_container(self, run: str) -> None:
        self.ssh(f"docker stop --time 60 abacus-run-{shlex.quote(run)}", timeout=180)

    def fetch(self, run: str) -> bool:
        result = self._ok(
            ["bash", str(VAST_DIR / "session.sh"), "fetch", "--run", run, *self._common_args()],
            timeout=3600,
        )
        return result.returncode == 0

    def restage(self) -> bool:
        """Restart a stopped box if needed, stage source_sha, run setup and preflight (session.sh up)."""
        result = self._ok(
            ["bash", str(VAST_DIR / "session.sh"), "up", "--yes", "--budget-reviewed", *self._common_args()],
            timeout=7200,
        )
        return result.returncode == 0


FIX_BRIEF = """\
An unattended Abacus run on the Vast GPU VM failed with a code error. You are in a fresh git
worktree on branch {branch}, at the exact commit the run used. The failed run's outputs (executed
notebook, notebook.log with the full traceback, run.log, timing.json) are in {outputs}.

Failure tail:
```
{tail}
```

Fix the root cause, following AGENTS.md exactly:
1. Write a failing regression test that reproduces this error and watch it fail for this reason.
2. Make the smallest fix that passes it. Run the affected suites in the `abacus` image as AGENTS.md
   describes. Regenerate the notebook export in the image if you edit the notebook.
3. Run the `reviewing-code` skill, fix every CRITICAL or HIGH finding, then
   `python3.12 scripts/pre_push_check.py --mark-reviewed`.
4. Commit on this branch. Do not push: the watcher pushes this branch once you exit.

Never: push, touch the Vast box (ssh, vastai, session.sh, manage.py), edit any other branch, use `git stash`, pass `--no-verify`, set
ABACUS_SKIP_PUSH_GATE, edit docs/preregistration.FROZEN.md, hand-patch a manifest, or re-pin
EDGES_DIGEST. If you cannot find the root cause with confidence, commit nothing and write your
diagnosis to {diagnosis} instead. A run on this fix is provisional until a teammate reviews it.
"""


# The session runs unattended, so it gets no way to reach the box or push. A deny list can be
# talked around (`bash -c`), so the box credentials are also kept out of its environment.
FIX_DENIED_TOOLS = ",".join(f"Bash({rule})" for rule in (
    "git push:*", "ssh:*", "scp:*", "rsync:*", "vastai:*", "bash scripts/vast/*", "python3 scripts/vast/*",
    "python3.12 scripts/vast/*", "gh:*",
))
FIX_HIDDEN_ENV = ("VAST_API_KEY", "VASTAI_BIN", "SSH_AUTH_SOCK", "GH_TOKEN", "GITHUB_TOKEN")


def default_fixer(run: str, attempt: int, sha: str, outputs: Path, tail: str, model: str) -> str | None:
    """Run the headless fix session; the pushed fix commit, or None."""
    branch = f"autofix/{run}-{attempt}"
    tree = REPO_ROOT.parent / f"abacus-autofix-{run}-{attempt}"
    added = subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "add", "-b", branch, str(tree), sha],
                           check=False, capture_output=True, text=True)
    if added.returncode != 0:
        return None
    brief = FIX_BRIEF.format(branch=branch, outputs=outputs, tail=tail[-6000:],
                             diagnosis=outputs.parent / f"{run}-autofix{attempt}.DIAGNOSIS.md")
    with (outputs.parent / f"{run}-autofix{attempt}.claude.log").open("w", encoding="utf-8") as log:
        try:
            subprocess.run(
                ["claude", "-p", brief, "--model", model, "--permission-mode", "acceptEdits",
                 "--allowedTools", "Bash,Read,Edit,Write,Glob,Grep,Skill", "--disallowedTools", FIX_DENIED_TOOLS],
                cwd=tree, check=False, stdout=log, stderr=subprocess.STDOUT, timeout=3 * 3600,
                env={key: value for key, value in os.environ.items() if key not in FIX_HIDDEN_ENV},
            )
        except (OSError, subprocess.SubprocessError):
            return None
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    descends = subprocess.run(["git", "-C", str(tree), "merge-base", "--is-ancestor", sha, head]).returncode == 0
    if head == sha or not descends:
        return None
    # The repo's pre-push hook still gates this push: it refuses a tree the session did not review.
    subprocess.run(["git", "-C", str(tree), "push", "-q", "origin", f"HEAD:refs/heads/{branch}"],
                   check=False, capture_output=True, text=True)
    remote = subprocess.run(["git", "-C", str(tree), "ls-remote", "origin", f"refs/heads/{branch}"],
                            capture_output=True, text=True).stdout.split()
    if not remote or remote[0] != head:
        return None
    return head


def set_source_sha(sha: str, run: str) -> Path:
    """Point the operator config at the fix commit; the original is kept beside it, per run."""
    backup = CONFIG.with_name(f"{CONFIG.name}.pre-autofix-{run}")
    shutil.copy2(CONFIG, backup)
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    value["source_sha"] = sha
    partial = CONFIG.with_name(CONFIG.name + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, CONFIG)
    return backup


def parse_cap_value(raw: str, *, flag_name: str, no_price_ceiling: bool) -> float | None:
    cleaned = raw.strip()
    if cleaned.lower() == "none":
        if not no_price_ceiling:
            raise ValueError(f"{flag_name} 'none' is only accepted together with --no-price-ceiling")
        return None
    try:
        parsed = float(cleaned)
    except ValueError as error:
        raise ValueError(f"{flag_name} must be a positive finite number or 'none'") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{flag_name} must be a positive finite number or 'none'")
    return parsed


def configured_total_cap(
    max_total_usd: str | None = None,
    *,
    no_price_ceiling: bool = False,
    environ: Mapping[str, str] | None = None,
) -> float | None:
    """Resolve total spend cap with precedence: flag > ABACUS_VAST_MAX_TOTAL_USD > config."""
    env = os.environ if environ is None else environ
    raw = max_total_usd
    if raw is None:
        env_val = env.get(ENV_MAX_TOTAL_USD, "").strip()
        if env_val:
            raw = env_val
    if raw is not None:
        return parse_cap_value(raw, flag_name="--max-total-usd", no_price_ceiling=no_price_ceiling)
    try:
        return float(json.loads(CONFIG.read_text(encoding="utf-8"))["rental"]["max_total_usd"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def notify(message: str) -> None:
    if shutil.which("osascript"):
        script = f"display notification {json.dumps(message)} with title \"Abacus run\""
        try:
            subprocess.run(["osascript", "-e", script], check=False, capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass


def send_hc_alert(
    target: str,
    message: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout: int = 30,
) -> bool:
    """Deliver an alert through `hc send <target> <message>`. Never raises."""
    command = [os.environ.get("HC_BIN", "hc"), "send", target, message]
    try:
        result = runner(command, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


@dataclass
class Watcher:
    run: str
    env: dict[str, str]
    max_hours: float
    box: Any
    log_path: Path
    caps: Caps = field(default_factory=Caps)
    extra_usd: float = 50.0
    interval: float = 120.0
    stall_minutes: float = 45.0
    heartbeat_file: str | None = None
    heartbeat_max_age_minutes: float = HEARTBEAT_MAX_AGE_MINUTES
    heartbeat_grace_minutes: float = HEARTBEAT_GRACE_MINUTES
    hc_target: str | None = None
    hc_sender: Callable[[str, str], Any] = send_hc_alert
    sync_dir: Path | None = None
    outputs_dir: Path = REPO_ROOT / "vast-outputs"
    fix_model: str = "sonnet"
    fixer: Callable[..., str | None] = default_fixer
    set_sha: Callable[[str, str], Path] = set_source_sha
    total_cap_usd: float | None = None
    notifier: Callable[[str], None] = notify
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    used: Used = field(default_factory=Used)
    attempt: str = ""
    provisional: bool = False
    note: str = ""  # appended to the final alert, e.g. that the config now points at a fix
    _credit_alert_tier: int = field(default=0, init=False)

    def _record(self, message: str) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"- {stamp} {message}\n")
        print(f"{stamp} {message}", flush=True)
        return stamp

    def event(self, message: str, *, alert: bool = False) -> None:
        stamp = self._record(message)
        if not alert:
            return
        try:
            self.notifier(message)
        except Exception as error:  # noqa: BLE001 - a failing alert command must never stop the watcher
            self._record(f"alert notifier failed ({type(error).__name__}: {error})")
        if self.hc_target:
            try:
                ok = self.hc_sender(self.hc_target, f"{stamp} {message}")
            except Exception as error:  # noqa: BLE001 - a failing alert command must never stop the watcher
                self._record(f"hc alert to `{self.hc_target}` failed ({type(error).__name__}: {error})")
            else:
                if ok is False:
                    self._record(f"hc alert to `{self.hc_target}` failed")

    def alarm(self, message: str) -> None:
        """Record and alert an operational alarm without triggering autofix or stopping the run."""
        self.event(f"ALARM: {message}", alert=True)

    def _probe(self) -> Probe | None:
        if self.heartbeat_file is not None:
            hb = self.heartbeat_file.replace("{run}", self.attempt)
            return self.box.probe(self.attempt, hb)
        return self.box.probe(self.attempt)

    def _sync_poll(self, *, live: bool) -> None:
        if self.sync_dir is None:
            return
        sync_fn = getattr(self.box, "sync", None)
        if sync_fn is None:
            return
        result: SyncResult = sync_fn(self.attempt, self.sync_dir / self.attempt, live=live)
        if result.ok:
            self.event(f"sync `{self.attempt}` OK ({result.files_checked} files verified)")
            return
        parts: list[str] = []
        if result.error:
            parts.append(result.error)
        if result.missing:
            parts.append(f"missing={','.join(result.missing[:5])}")
        if result.mismatched:
            parts.append(f"mismatched={','.join(result.mismatched[:5])}")
        detail = "; ".join(parts) or "verification failed"
        self.alarm(f"sync `{self.attempt}` MISMATCH ({detail})")

    def _check_credit(self) -> None:
        credit_fn = getattr(self.box, "credit_status", None)
        if credit_fn is None:
            return
        status: CreditStatus | None = credit_fn()
        if status is None or status.hours_left is None:
            return
        hours = status.hours_left
        if hours >= CREDIT_WARN_HOURS:
            self._credit_alert_tier = 0
            return
        if hours < CREDIT_CRIT_HOURS:
            if self._credit_alert_tier < 2:
                self._credit_alert_tier = 2
                self.alarm(
                    f"Vast credit critically low: ${status.credit_usd:.2f} left at "
                    f"${status.burn_per_hour_usd:.2f}/h ({hours:.2f} h < {CREDIT_CRIT_HOURS:.0f} h)"
                )
            return
        if self._credit_alert_tier < 1:
            self._credit_alert_tier = 1
            self.alarm(
                f"Vast credit low: ${status.credit_usd:.2f} left at "
                f"${status.burn_per_hour_usd:.2f}/h ({hours:.2f} h < {CREDIT_WARN_HOURS:.0f} h)"
            )

    def spend(self) -> tuple[str | None, float | None, float | None]:
        status = self.box.status()
        return status.get("actual_status"), status.get("spend_usd"), status.get("hourly_usd")

    def start(self, run: str) -> bool:
        self.attempt = run
        if self.box.launch(run, self.env, self.max_hours):
            self.event(f"launched `{run}` with {self.env or 'no ABACUS_6A_ settings'}")
            return True
        self.event(f"could not launch `{run}`", alert=True)
        return False

    def wait(self) -> tuple[dict[str, Any], str, bool] | str:
        """Poll until the attempt writes timing.json, or return the box status when it cannot be reached.

        Progress is a growing notebook.log or the run container gaining CPU time: the log is written
        only at cell boundaries, and one cell can run for hours.
        """
        started = self.clock()
        last_size, last_cpu, last_change, stalled, misses = -1, -1.0, started, False, 0
        heartbeat_alarmed = False
        heartbeat_missing_alarmed = False
        while True:
            self.sleep(self.interval)
            self._check_credit()
            probe = self._probe()
            if probe is None:
                misses += 1
                actual, _, _ = self.spend()
                if actual != "running" or misses >= UNREACHABLE_LIMIT:
                    self.event(f"box unreachable ({actual or 'status unknown'}, {misses} polls)", alert=True)
                    return actual or "unknown"
                continue
            misses = 0
            self._sync_poll(live=(probe.timing is None and probe.alive))
            if probe.timing is not None:
                return probe.timing, probe.tail, stalled
            if not probe.alive:  # the launcher died, or the stop finished, without writing timing.json
                return {"exit_code": None}, probe.tail, True
            if probe.heartbeat_age_seconds is None:
                heartbeat_alarmed = False
                if not heartbeat_missing_alarmed and self.clock() - started > self.heartbeat_grace_minutes * 60:
                    elapsed_min = (self.clock() - started) / 60.0
                    self.alarm(
                        f"`{self.attempt}` heartbeat file missing ({elapsed_min:.1f} min since launch > "
                        f"{self.heartbeat_grace_minutes:.0f} min grace)"
                    )
                    heartbeat_missing_alarmed = True
            else:
                heartbeat_missing_alarmed = False
                if probe.heartbeat_age_seconds > self.heartbeat_max_age_minutes * 60:
                    if not heartbeat_alarmed:
                        age_min = probe.heartbeat_age_seconds / 60.0
                        self.alarm(
                            f"`{self.attempt}` heartbeat stale ({age_min:.1f} min > "
                            f"{self.heartbeat_max_age_minutes:.0f} min)"
                        )
                        heartbeat_alarmed = True
                else:
                    heartbeat_alarmed = False
            if probe.log_size != last_size or probe.cpu_seconds - last_cpu >= CPU_PROGRESS_SECONDS:
                last_size, last_cpu, last_change = probe.log_size, probe.cpu_seconds, self.clock()
            elif not stalled and self.clock() - last_change > self.stall_minutes * 60:
                self.event(
                    f"`{self.attempt}`: no log or CPU progress for {self.stall_minutes:.0f} min; stopping it",
                    alert=True,
                )
                self.box.stop_container(self.attempt)
                stalled = True

    def watch(self) -> str:
        """loop(), but an unexpected error is logged and alerted instead of ending the watch silently."""
        try:
            return self.loop()
        except Exception as error:  # noqa: BLE001 - the alert is the point
            self.event(f"watcher crashed ({type(error).__name__}: {error}); box left up{self.note}", alert=True)
            return "halt"

    def affordable(self, budget: Budget) -> bool:
        _, spend, _ = self.spend()
        if budget.allows_another(spend):
            return True
        shown = "unknown" if spend is None else f"${spend:.2f}"
        self.event(f"spend {shown} leaves no room for another attempt; box left up{self.note}", alert=True)
        return False

    def loop(self) -> str:
        actual, spend, hourly = self.spend()
        if spend is None or hourly is None:
            self.event(f"spend or hourly rate unknown (box {actual}); not launching", alert=True)
            return "halt"
        budget = Budget.start(spend, hourly, self.max_hours, self.extra_usd, self.total_cap_usd)
        self.event(f"watching `{self.run}`: box {actual}, spend ${spend:.2f}, ceiling ${budget.ceiling_usd:.2f}")
        if not self.start(self.run):
            return "halt"
        while True:
            finished = self.wait()
            if isinstance(finished, str):
                if finished == "running":  # running but unreachable: restaging would start a second run beside it
                    self.event(f"`{self.attempt}` unreachable on a running box; halted, box left up{self.note}", alert=True)
                    return "halt"
                category, tail, restart, copied = "infra", "", True, ""
            else:
                timing, tail, stalled = finished
                category, restart = classify(timing, tail, stalled=stalled), False
                copied = "outputs copied back" if self.box.fetch(self.attempt) else "outputs NOT copied back"
                self.event(
                    f"`{self.attempt}` ended: {category}, exit {timing.get('exit_code')}, {copied}",
                    alert=(category == "infra"),
                )
            _, spend, _ = self.spend()
            action = decide(category, self.used, self.caps, budget, spend)
            if action == "finish":
                label = " (PROVISIONAL: includes an unreviewed autofix)" if self.provisional else ""
                self.event(f"`{self.attempt}` succeeded{label}; {copied}; box left up{self.note}", alert=True)
                return "success"
            if action == "halt":
                shown = "unknown" if spend is None else f"${spend:.2f}"
                self.event(f"halted after `{self.attempt}` ({category}); spend {shown}; box left up{self.note}", alert=True)
                return "halt"
            if action == "relaunch":
                self.used.infra += 1
                if restart and not self.box.restage():
                    self.event(f"restarting and restaging the box failed{self.note}", alert=True)
                    return "halt"
                if restart and not self.affordable(budget):
                    return "halt"
                if is_oom(tail):
                    self.env = halved_workers(self.env)
                if not self.start(f"{self.run}-retry{self.used.infra}"):
                    return "halt"
                continue
            self.used.fixes += 1
            self.event(f"`{self.attempt}` failed in code; starting autofix {self.used.fixes}", alert=True)
            sha = json.loads(CONFIG.read_text(encoding="utf-8"))["source_sha"] if CONFIG.exists() else ""
            fix = self.fixer(self.run, self.used.fixes, sha, self.outputs_dir / self.attempt, tail, self.fix_model)
            if fix is None:
                self.event("autofix produced no pushed fix; see the DIAGNOSIS and claude logs", alert=True)
                return "halt"
            backup = self.set_sha(fix, self.attempt)
            self.provisional = True
            self.note = f"; instance.json now points at fix {fix[:7]} (original in {backup.name})"
            if not self.affordable(budget):
                return "halt"
            if not self.box.restage():
                self.event(f"restaging fix {fix[:7]} failed{self.note}", alert=True)
                return "halt"
            if not self.affordable(budget):
                return "halt"
            self.event(f"autofix pushed {fix[:7]}; box restaged")
            if not self.start(f"{self.run}-autofix{self.used.fixes}"):
                return "halt"


def parse_env(pairs: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not (ENV_KEY.fullmatch(key) or key in EXTRA_ENV_KEYS):
            raise argparse.ArgumentTypeError(
                f"--env takes {FORWARDED_PREFIX}NAME=VALUE or ABACUS_WORKER_GPUS/ABACUS_MPS_PIPE_PREFIX, not {pair!r}"
            )
        env[key] = value
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run name; attempts add -retryN or -autofixN")
    parser.add_argument("--env", action="append", default=[], metavar="ABACUS_6A_NAME=VALUE")
    parser.add_argument("--max-hours", type=float, required=True, help="per-attempt deadline")
    parser.add_argument("--extra-usd", type=float, default=50.0, help="spend allowed beyond one attempt's worst case")
    parser.add_argument("--box", default=None, help="box label mapped to ~/.abacus/vast/<label>.json and forwarded to manage.py/session.sh")
    parser.add_argument("--max-hourly-usd", default=None, help="per-run hourly USD cap (or 'none' with --no-price-ceiling)")
    parser.add_argument("--max-total-usd", default=None, help="per-run total USD cap (or 'none' with --no-price-ceiling)")
    parser.add_argument("--no-price-ceiling", action="store_true", help="allow 'none' for --max-hourly-usd or --max-total-usd")
    parser.add_argument("--infra-retries", type=int, default=3)
    parser.add_argument("--code-fixes", type=int, default=1)
    parser.add_argument("--interval", type=float, default=120.0, help="seconds between polls")
    parser.add_argument("--stall-minutes", type=float, default=45.0, help="setup alone idles ~30 min")
    parser.add_argument(
        "--heartbeat-file", default=None,
        help="VM heartbeat path relative to ~/abacus (default outputs/<run>/heartbeat.json; {run} expands to attempt)",
    )
    parser.add_argument(
        "--heartbeat-max-age-minutes", type=float, default=HEARTBEAT_MAX_AGE_MINUTES,
        help="alarm if a live run's heartbeat is older than this many minutes",
    )
    parser.add_argument(
        "--heartbeat-grace-minutes", type=float, default=HEARTBEAT_GRACE_MINUTES,
        help="alarm if a live run's heartbeat file is still missing after this many minutes",
    )
    parser.add_argument("--hc-target", default=None, help="herdr target for `hc send <target> <msg>` alerts")
    parser.add_argument(
        "--sync-dir", type=Path, default=None,
        help="local directory for per-poll off-box rsync backups (default vast-outputs/sync[/<box>])",
    )
    parser.add_argument("--no-sync", action="store_true", help="disable per-poll off-box rsync")
    parser.add_argument("--fix-model", default="sonnet")
    parser.add_argument("--log", type=Path, help="Markdown event log (default vast-outputs[/<box>]/<run>.watch.md)")
    args = parser.parse_args(argv)
    if not RUN_NAME.fullmatch(args.run):
        parser.error("--run must be 1-48 letters, digits, dots, underscores or hyphens")
    if args.box is not None and not SAFE_BOX_LABEL.fullmatch(args.box):
        parser.error("--box must contain 1-63 letters, digits, dots, underscores, or hyphens")
    if args.max_hours <= 0:
        parser.error("--max-hours must be positive")
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.heartbeat_max_age_minutes <= 0:
        parser.error("--heartbeat-max-age-minutes must be positive")
    if args.heartbeat_grace_minutes <= 0:
        parser.error("--heartbeat-grace-minutes must be positive")
    eff_hourly = args.max_hourly_usd if args.max_hourly_usd is not None else (os.environ.get(ENV_MAX_HOURLY_USD, "").strip() or None)
    eff_total = args.max_total_usd if args.max_total_usd is not None else (os.environ.get(ENV_MAX_TOTAL_USD, "").strip() or None)
    try:
        env = parse_env(args.env)
        if eff_hourly is not None:
            parse_cap_value(eff_hourly, flag_name="--max-hourly-usd", no_price_ceiling=args.no_price_ceiling)
        total_cap = configured_total_cap(max_total_usd=eff_total, no_price_ceiling=args.no_price_ceiling)
    except (argparse.ArgumentTypeError, ValueError) as error:
        parser.error(str(error))
    outputs_dir = REPO_ROOT / "vast-outputs" / args.box if args.box else REPO_ROOT / "vast-outputs"
    default_sync_dir = REPO_ROOT / "vast-outputs" / "sync" / args.box if args.box else REPO_ROOT / "vast-outputs" / "sync"
    watcher = Watcher(
        run=args.run, env=env, max_hours=args.max_hours,
        box=Box(
            box=args.box,
            max_hourly_usd=eff_hourly,
            max_total_usd=eff_total,
            no_price_ceiling=args.no_price_ceiling,
        ),
        log_path=args.log or outputs_dir / f"{args.run}.watch.md",
        outputs_dir=outputs_dir,
        caps=Caps(args.infra_retries, args.code_fixes), extra_usd=args.extra_usd,
        interval=args.interval, stall_minutes=args.stall_minutes,
        heartbeat_file=args.heartbeat_file, heartbeat_max_age_minutes=args.heartbeat_max_age_minutes,
        heartbeat_grace_minutes=args.heartbeat_grace_minutes,
        hc_target=args.hc_target, sync_dir=None if args.no_sync else (args.sync_dir or default_sync_dir),
        fix_model=args.fix_model, total_cap_usd=total_cap,
    )
    return 0 if watcher.watch() == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
