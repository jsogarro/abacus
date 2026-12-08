#!/usr/bin/env python3
"""Launch a headless run on the Vast VM and watch it unattended, from the operator's computer.

Every poll re-resolves the VM's SSH address (Vast can change it mid-rental), reads the run's
outputs on the VM, syncs `outputs/<run>/` off-box via rsync + sha256sum (immutable files while
live, full verification once `timing.json` exists), checks heartbeat staleness/grace, and checks
Vast account credit against live instance burn (`< 3 h` and `< 1 h` alarms). When the run ends it
copies the outputs back (`session.sh fetch`, retried with backoff). A failure is classified and
handled within fixed caps:

- infra (CUDA out of memory, NVML/CUDA/MPS init loss, BrokenProcessPool, a dead kernel, a stalled
  log, a stopped box): relaunch on the same commit, halving ABACUS_6A_WORKERS after an out-of-memory
  error, restarting a stopped box first;
- code (a traceback): a headless `claude -p` session fixes it test-first on an `autofix/` branch in
  a new worktree and pushes that branch; a per-box config copy is written at mode 600, the box is
  restaged with `session.sh up --provisional`, and the run is relaunched as `<run>-autofix<n>`.
  Such a run is provisional, never the registered run;
- otherwise, or once a cap or the spend ceiling is reached: halt, leaving the box up.

Each event goes to a Markdown log and timestamped stdout; alerts and alarms also go to macOS
notifications and `hc send` when `--hc-target` is set. The box is never stopped or destroyed.
"""

from __future__ import annotations

import argparse
import contextlib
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
if str(VAST_DIR) not in sys.path:
    sys.path.insert(0, str(VAST_DIR))
import manage as _vast_manage  # noqa: E402  # sibling script imported after adding VAST_DIR to sys.path
import serve_notebook as _serve_notebook  # noqa: E402  # sibling script imported after adding VAST_DIR to sys.path

CONFIG = Path(os.environ.get("ABACUS_VAST_CONFIG", REPO_ROOT / "infra" / "vast" / "instance.json"))
STATE_FILE = Path.home() / ".abacus" / "vast" / "vast-instance.json"
OPERATOR = os.environ.get("ABACUS_VAST_OPERATOR", "abacus")
ENV_KEY = re.compile(r"ABACUS_6A_[A-Z0-9_]+")
FORWARDED_VARS = _serve_notebook.FORWARDED_VARS
TERMINAL_STOPPED_STATUSES = frozenset(_vast_manage.TERMINAL_INSTANCE_STATUSES) - {"unknown"}
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}")  # serve_notebook allows 64; we add suffixes
SAFE_BOX_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
FORWARDED_PREFIX = "ABACUS_6A_"
ENV_MAX_HOURLY_USD = "ABACUS_VAST_MAX_HOURLY_USD"
ENV_MAX_TOTAL_USD = "ABACUS_VAST_MAX_TOTAL_USD"
SSH_OPTS = ["-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

MPS_PATTERNS = (
    "nvidia-cuda-mps",
    "CUDA_ERROR_MPS",
    "all CUDA-capable devices are busy",
    "MPS daemon failed to start",
    "MPS control socket",
)
CUDA_WORKER_INFRA_PATTERNS = (
    "CUDA probe failed on GPU",
    "Worker GPU setup failed",
    "Can't initialize NVML",
    "CUDA driver initialization failed",
    "CUDA initialization:",
    "no CUDA-capable device",
    "CUDA unavailable", "CUDA is not available",
    "torch.cuda.is_available() is False",
    "BrokenProcessPool",
    "cudaErrorDevicesUnavailable",
    "unspecified launch failure",
    "NCCL error",
)
INFRA_PATTERNS = (
    "CUDA out of memory", "OutOfMemoryError", "CUDA error: out of memory",
    "DeadKernelError", "Kernel died", "kernel died", "Killed",
    "No space left on device",
    *CUDA_WORKER_INFRA_PATTERNS,
    *MPS_PATTERNS,
)
# Exclude identifier-prefixed names like PYTORCH_NVML_BASED_CUDA_CHECK (same rule as walkforward.py).
_NVML_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])NVML")
OOM_PATTERNS = INFRA_PATTERNS[:3]
UNREACHABLE_LIMIT = 6  # consecutive polls without SSH while the box reports running
CPU_PROGRESS_SECONDS = 60.0  # container CPU time that counts as progress while notebook.log is quiet
HEARTBEAT_MAX_AGE_MINUTES = 10.0
HEARTBEAT_GRACE_MINUTES = 20.0
MPS_CHECK_DELAY_SECONDS = 300.0
MPS_CHECK_DEADLINE_SECONDS = 1800.0
CREDIT_WARN_HOURS = 3.0
CREDIT_CRIT_HOURS = 1.0
HELPER_RETRY_BACKOFFS = (30.0, 60.0, 120.0)
LAUNCH_CONFIRM_DELAYS = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0)  # ~2 min bounded startup confirmation
SYNC_EXCLUDES = (".*.tmp", "*.partial")
LIVE_VERIFY_EXCLUDES = ("nvidia-smi.csv", "*.log", "heartbeat.json", "*.ipynb")
_MANIFEST_LINE = re.compile(r"([0-9a-fA-F]{64}) [ \*](.+)")


def ssh_opts() -> list[str]:
    opts = list(SSH_OPTS)
    key = os.environ.get("ABACUS_VAST_SSH_KEY", "").strip()
    if key:
        opts.extend(["-i", key])
    return opts


def default_outputs_root(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = env.get("ABACUS_VAST_OUTPUTS", "").strip()
    return Path(raw) if raw else REPO_ROOT / "vast-outputs"


def expand_env_for_run(env: Mapping[str, str], run: str) -> dict[str, str]:
    """Expand ``{run}`` placeholders in every environment value for one attempt."""
    return {key: value.replace("{run}", run) for key, value in env.items()}


def container_path_to_vm_path(path: str) -> str:
    """Map container ``/outputs/...`` paths to VM-relative ``outputs/...`` under ``~/abacus``."""
    if path == "/outputs":
        return "outputs"
    if path.startswith("/outputs/"):
        return path.removeprefix("/")
    return path


def launch_metadata(env: Mapping[str, str], max_hours: float, *, mps: bool, source_sha: str) -> dict[str, Any]:
    return {
        "env": dict(sorted(env.items())),
        "mps": bool(mps),
        "max_hours": float(max_hours),
        "source_sha": source_sha,
    }


def launch_meta_mismatch(actual: dict[str, Any] | None, expected: dict[str, Any]) -> str | None:
    if not isinstance(actual, dict):
        return "missing launch.json on live run"
    diffs: list[str] = []
    if actual.get("env") != expected["env"]:
        diffs.append(f"env: {actual.get('env')!r} != {expected['env']!r}")
    if actual.get("mps") is not expected["mps"]:
        diffs.append(f"mps: {actual.get('mps')!r} != {expected['mps']!r}")
    try:
        actual_hours = float(actual["max_hours"]) if "max_hours" in actual else None
    except (TypeError, ValueError):
        actual_hours = None
    if actual_hours != expected["max_hours"]:
        diffs.append(f"max_hours: {actual.get('max_hours')!r} != {expected['max_hours']!r}")
    if actual.get("source_sha") != expected["source_sha"]:
        diffs.append(f"source_sha: {actual.get('source_sha')!r} != {expected['source_sha']!r}")
    if not diffs:
        return None
    return f"launch.json mismatch ({'; '.join(diffs)})"


def validate_workers_env(env: Mapping[str, str]) -> None:
    if "ABACUS_6A_WORKERS" not in env:
        return
    raw = env["ABACUS_6A_WORKERS"]
    try:
        workers = int(raw)
    except ValueError as error:
        raise ValueError(f"ABACUS_6A_WORKERS must be a positive integer, got {raw!r}") from error
    if workers < 1:
        raise ValueError(f"ABACUS_6A_WORKERS must be a positive integer, got {raw!r}")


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
    if (
        any(pattern in tail for pattern in INFRA_PATTERNS)
        or _NVML_TOKEN_RE.search(tail) is not None
    ):
        return "infra"
    return "code"


def mps_failure_cause(tail: str, *, under_mps: bool = False) -> str | None:
    """Return the matched MPS failure signature in ``tail``, or None.

    When ``under_mps`` is True, any CUDA/NVML/worker-setup infra signature is also treated as
    MPS-caused so the watcher takes its single no-MPS fallback instead of retrying under MPS.
    """
    for pattern in MPS_PATTERNS:
        if pattern in tail:
            return pattern
    if under_mps:
        for pattern in CUDA_WORKER_INFRA_PATTERNS:
            if pattern in tail:
                return pattern
        if _NVML_TOKEN_RE.search(tail) is not None:
            return "NVML"
    return None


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


def launch_script(run: str, env: dict[str, str], max_hours: float, *, mps: bool = False) -> str:
    """The remote shell line that starts serve_notebook detached, so a dropped SSH session does not kill it."""
    settings = " ".join(f"{key}={shlex.quote(value)}" for key, value in sorted(env.items()))
    mps_flag = " --mps" if mps else ""
    return (
        f'cd "$HOME/abacus-src" && {settings} nohup setsid python3 scripts/vast/serve_notebook.py '
        f'--root "$HOME/abacus" --execute {shlex.quote(run)} --max-hours {max_hours}{mps_flag} '
        f'> "$HOME/{run}.launch.log" 2>&1 < /dev/null &'
    )


def mps_check_command(run: str) -> str:
    container = f"abacus-run-{run}"
    return f'cd "$HOME/abacus-src" && python3 scripts/vast/serve_notebook.py mps-check --container {shlex.quote(container)}'


WRITE_LAUNCH_META_PY = r'''import json, os, sys
run = sys.argv[1]
payload = json.loads(sys.argv[2])
d = os.path.join(os.path.expanduser("~/abacus"), "outputs", run)
os.makedirs(d, exist_ok=True)
tmp = os.path.join(d, f".launch.json.{os.getpid()}.tmp")
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)
    f.write("\n")
os.replace(tmp, os.path.join(d, "launch.json"))
'''


# Runs on the VM: one JSON line describing outputs/<run> and whether its processes are alive.
PROBE_PY = r'''import json, os, subprocess, sys, time
run = sys.argv[1]
hb_arg = sys.argv[2] if len(sys.argv) > 2 else ""
root_arg = sys.argv[3] if len(sys.argv) > 3 else ""
base = os.path.expanduser("~/abacus")
d = os.path.join(base, "outputs", run)
out = {"timing": None, "log_size": 0, "tail": "", "heartbeat_age_seconds": None,
       "run_log_exists": False, "container_exists": False, "has_records": False, "launch_meta": None}
hb = os.path.expanduser(hb_arg) if hb_arg else os.path.join(d, "heartbeat.json")
if not os.path.isabs(hb):
    hb = os.path.join(base, hb)
if os.path.isfile(hb):
    out["heartbeat_age_seconds"] = max(0.0, time.time() - os.path.getmtime(hb))
lm = os.path.join(d, "launch.json")
if os.path.isfile(lm):
    try:
        with open(lm, encoding="utf-8") as f:
            parsed = json.load(f)
        if isinstance(parsed, dict):
            out["launch_meta"] = parsed
    except (OSError, ValueError):
        pass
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
        elif name == "run.log":
            out["run_log_exists"] = True
        with open(p, "rb") as f:
            f.seek(max(0, size - 8000))
            out["tail"] += f.read().decode("utf-8", "replace")
scan_roots = [d]
if root_arg:
    rr = os.path.expanduser(root_arg)
    if not os.path.isabs(rr):
        rr = os.path.join(base, rr)
    if os.path.abspath(rr) != os.path.abspath(d):
        scan_roots.append(rr)
for scan in scan_roots:
    if out["has_records"] or not os.path.isdir(scan):
        continue
    for _, _, filenames in os.walk(scan):
        if any(name.endswith(".pkl") and not name.startswith(".") for name in filenames):
            out["has_records"] = True
            break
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
out["container_exists"] = found(["docker", "ps", "-a", "-q", "--filter", "name=^abacus-run-" + run + "$"])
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
    run_log_exists: bool = False
    container_exists: bool = False
    has_records: bool = False
    launch_meta: dict[str, Any] | None = None

    @property
    def started(self) -> bool:
        return self.run_log_exists or self.container_exists or self.alive or self.timing is not None


@dataclass(frozen=True)
class SyncResult:
    ok: bool
    files_checked: int
    missing: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    error: str | None = None


def _format_sync_failure(result: SyncResult) -> str:
    parts: list[str] = []
    if result.error:
        parts.append(result.error)
    if result.missing:
        parts.append(f"missing={','.join(result.missing[:5])}")
    if result.mismatched:
        parts.append(f"mismatched={','.join(result.mismatched[:5])}")
    if result.extra:
        parts.append(f"extra={','.join(result.extra[:5])}")
    return "; ".join(parts) or "verification failed"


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
    extra = tuple(sorted(path for path in local if path not in remote))
    return SyncResult(
        ok=not missing and not mismatched and not extra,
        files_checked=len(remote),
        missing=missing,
        mismatched=mismatched,
        extra=extra,
    )


def remote_manifest_command(run: str, *, live: bool = False) -> str:
    excludes = " ".join(f"! -name {shlex.quote(pattern)}" for pattern in _verify_excludes(live=live))
    return (
        f'd="$HOME/abacus/outputs/"{shlex.quote(run)}; '
        f'if [ -d "$d" ]; then cd "$d" && find . -type f {excludes} -exec sha256sum {{}} +; fi'
    )


class Box:
    """The real VM, reached through session.sh, manage.py, vastai and ssh."""

    def __init__(  # noqa: PLR0913  # keyword-only CLI/box configuration parameters
        self,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        *,
        box: str | None = None,
        max_hourly_usd: str | None = None,
        max_total_usd: str | None = None,
        no_price_ceiling: bool = False,
        config: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
        launch_confirm_delays: tuple[float, ...] = LAUNCH_CONFIRM_DELAYS,
    ) -> None:
        if box is not None and not SAFE_BOX_LABEL.fullmatch(box):
            raise ValueError("--box must contain 1-63 letters, digits, dots, underscores, or hyphens")
        self.run_cmd = runner
        self.box = box
        self.max_hourly_usd = max_hourly_usd
        self.max_total_usd = max_total_usd
        self.no_price_ceiling = no_price_ceiling
        self.config = config
        self.sleep = sleep
        self.launch_confirm_delays = launch_confirm_delays
        self.last_launch_error: str | None = None
        self.last_launch_adopted: bool = False
        self.host = ""
        self.port = ""

    def _config(self) -> Path:
        return self.config if self.config is not None else CONFIG

    def _session_env(self) -> dict[str, str] | None:
        if self.config is None:
            return None
        return {**os.environ, "ABACUS_VAST_CONFIG": str(self.config)}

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
            [sys.executable, str(VAST_DIR / "manage.py"), "status", "--config", str(self._config()), *self._common_args()],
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
        command = ["ssh", *ssh_opts(), "-p", self.port, f"{OPERATOR}@{self.host}", remote]
        return self._ok(command, input=stdin, timeout=timeout)

    def probe(
        self,
        run: str,
        heartbeat_file: str | None = None,
        records_root: str | None = None,
    ) -> Probe | None:
        if not self.resolve():
            return None
        command = f"python3 - {shlex.quote(run)}"
        if heartbeat_file or records_root:
            command += f" {shlex.quote(heartbeat_file or '')}"
        if records_root:
            command += f" {shlex.quote(records_root)}"
        result = self.ssh(command, stdin=PROBE_PY)
        try:
            value = json.loads(result.stdout) if result.returncode == 0 else None
            if not isinstance(value, dict):
                return None
            raw_meta = value.get("launch_meta")
            return Probe(
                value["timing"], value["log_size"], value["tail"], value["alive"],
                value["cpu_seconds"], value.get("heartbeat_age_seconds"),
                bool(value.get("run_log_exists", False)),
                bool(value.get("container_exists", False)),
                bool(value.get("has_records", False)),
                raw_meta if isinstance(raw_meta, dict) else None,
            )
        except (ValueError, KeyError, TypeError):
            return None

    def sync(self, run: str, local_dir: Path, *, live: bool = False) -> SyncResult:
        if not self.resolve():
            return SyncResult(ok=False, files_checked=0, error="could not resolve SSH address")
        try:
            local_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            return SyncResult(ok=False, files_checked=0, error=str(error))
        ssh_cmd = " ".join(shlex.quote(arg) for arg in ["ssh", *ssh_opts(), "-p", self.port])
        rsync_cmd = [os.environ.get("RSYNC_BIN", "rsync"), "-a", "--delete"]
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

    def _configured_source_sha(self) -> str:
        try:
            value = json.loads(self._config().read_text(encoding="utf-8")).get("source_sha", "")
            return str(value) if value is not None else ""
        except (OSError, ValueError, TypeError):
            return ""

    def _write_launch_metadata(self, run: str, metadata: dict[str, Any]) -> bool:
        if not self.resolve():
            return False
        cmd = f"python3 - {shlex.quote(run)} {shlex.quote(json.dumps(metadata, sort_keys=True))}"
        return self.ssh(cmd, stdin=WRITE_LAUNCH_META_PY, timeout=60).returncode == 0

    def _check_existing_launch(self, run: str, existing: Probe, expected: dict[str, Any]) -> bool | None:
        if existing.alive:
            mismatch = launch_meta_mismatch(existing.launch_meta, expected)
            if mismatch is not None:
                self.last_launch_error = mismatch
                print(f"error: {mismatch}", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
                return False
            self.last_launch_adopted = True
            return True
        if existing.run_log_exists or existing.timing is not None:
            self.last_launch_error = f"outputs/{run}: run dir already exists"
            print(f"error: {self.last_launch_error}", file=sys.stderr)  # noqa: T201  # operator CLI error to stderr
            return False
        if existing.container_exists:
            return False
        return None

    def _confirm_launch_started(self, run: str, expected: dict[str, Any]) -> bool:
        for delay in (None, *self.launch_confirm_delays):
            if delay is not None:
                self.sleep(delay)
            confirmed = self.probe(run)
            if confirmed is not None and confirmed.started:
                if not self._write_launch_metadata(run, expected):
                    print(f"warning: could not write outputs/{run}/launch.json", file=sys.stderr)  # noqa: T201  # operator CLI warning to stderr
                return True
        return False

    def launch(self, run: str, env: dict[str, str], max_hours: float, *, mps: bool = False) -> bool:
        self.last_launch_error = None
        self.last_launch_adopted = False
        if not self.resolve():
            return False
        expected = launch_metadata(env, max_hours, mps=mps, source_sha=self._configured_source_sha())
        existing = self.probe(run)
        if existing is not None:
            outcome = self._check_existing_launch(run, existing, expected)
            if outcome is not None:
                return outcome
        # Confirm startup by probing regardless of the launch SSH exit code: a dropped SSH session
        # can return non-zero even after serve_notebook started remotely. Never re-run launch_script.
        self.ssh(launch_script(run, env, max_hours, mps=mps))
        return self._confirm_launch_started(run, expected)

    def mps_check(self, run: str) -> tuple[bool, str]:
        if not self.resolve():
            return False, "could not resolve SSH address"
        result = self.ssh(mps_check_command(run), timeout=60)
        detail = result.stdout.strip() or result.stderr.strip() or f"exit {result.returncode}"
        return result.returncode == 0, detail

    def stop_container(self, run: str) -> None:
        self.ssh(f"docker stop --time 60 abacus-run-{shlex.quote(run)}", timeout=180)

    def fetch(self, run: str) -> bool:
        kwargs: dict[str, Any] = {"timeout": 3600}
        env = self._session_env()
        if env is not None:
            kwargs["env"] = env
        result = self._ok(
            ["bash", str(VAST_DIR / "session.sh"), "fetch", "--run", run, *self._common_args()],
            **kwargs,
        )
        return result.returncode == 0

    def restage(self, *, provisional: bool = False) -> bool:
        """Restart a stopped box if needed, stage source_sha, run setup and preflight (session.sh up)."""
        cmd = ["bash", str(VAST_DIR / "session.sh"), "up", "--yes", "--budget-reviewed"]
        if provisional:
            cmd.append("--provisional")
        cmd.extend(self._common_args())
        kwargs: dict[str, Any] = {"timeout": 7200}
        env = self._session_env()
        if env is not None:
            kwargs["env"] = env
        result = self._ok(cmd, **kwargs)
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


def set_source_sha(sha: str, run: str, *, box: str | None = None, config: Path | None = None) -> Path:
    """Write a per-box (or per-run) config copy pointing at the fix commit with mode 600.

    Leaves the shared config file untouched so concurrent boxes keep their own commit.
    """
    source = CONFIG if config is None else config
    label = box or run
    target = source.with_name(f"{source.stem}.{label}{source.suffix}")
    value = json.loads(source.read_text(encoding="utf-8"))
    value["source_sha"] = sha
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.chmod(0o600)
    partial.replace(target)
    return target


def parse_cap_value(raw: str, *, flag_name: str, no_price_ceiling: bool) -> float | None:
    try:
        return _vast_manage._parse_cap_value(raw, flag_name=flag_name, no_price_ceiling=no_price_ceiling)
    except _vast_manage.PlanError as error:
        raise ValueError(str(error)) from error


def configured_max_runtime_hours() -> float | None:
    try:
        return float(json.loads(CONFIG.read_text(encoding="utf-8"))["rental"]["max_runtime_hours"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def configured_hourly_cap(
    max_hourly_usd: str | None = None,
    *,
    no_price_ceiling: bool = False,
    environ: Mapping[str, str] | None = None,
) -> float | None:
    """Resolve hourly rate cap with precedence: flag > ABACUS_VAST_MAX_HOURLY_USD > config."""
    env = os.environ if environ is None else environ
    raw = max_hourly_usd
    if raw is None:
        env_val = env.get(ENV_MAX_HOURLY_USD, "").strip()
        if env_val:
            raw = env_val
    if raw is not None:
        return parse_cap_value(raw, flag_name="--max-hourly-usd", no_price_ceiling=no_price_ceiling)
    if no_price_ceiling:
        return None
    try:
        return float(json.loads(CONFIG.read_text(encoding="utf-8"))["rental"]["max_hourly_usd"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def configured_total_cap(
    max_total_usd: str | None = None,
    *,
    no_price_ceiling: bool = False,
    environ: Mapping[str, str] | None = None,
    require_config: bool = False,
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
    if no_price_ceiling:
        return None
    try:
        return float(json.loads(CONFIG.read_text(encoding="utf-8"))["rental"]["max_total_usd"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        if require_config:
            raise ValueError(
                f"cannot read rental.max_total_usd from {CONFIG} ({error}); "
                "pass --max-total-usd, set ABACUS_VAST_MAX_TOTAL_USD, or pass --no-price-ceiling"
            ) from error
        return None


def notify(message: str) -> None:
    if shutil.which("osascript"):
        script = f"display notification {json.dumps(message)} with title \"Abacus run\""
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["osascript", "-e", script], check=False, capture_output=True, timeout=30)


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
    outputs_dir: Path = field(default_factory=default_outputs_root)
    fix_model: str = "sonnet"
    fixer: Callable[..., str | None] = default_fixer
    set_sha: Callable[..., Path] = set_source_sha
    total_cap_usd: float | None = None
    hourly_cap_usd: float | None = None
    mps: bool = False
    mps_fallback: bool = True
    mps_check_delay_seconds: float = MPS_CHECK_DELAY_SECONDS
    mps_check_deadline_seconds: float = MPS_CHECK_DEADLINE_SECONDS
    retry_backoffs: tuple[float, ...] = HELPER_RETRY_BACKOFFS
    notifier: Callable[[str], None] = notify
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    used: Used = field(default_factory=Used)
    attempt: str = ""
    provisional: bool = False
    note: str = ""  # appended to the final alert, e.g. that the config now points at a fix
    _credit_alert_tier: int = field(default=0, init=False)
    _sync_alarmed: bool = field(default=False, init=False)
    _last_sync_ok: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        validate_workers_env(self.env)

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
        except (OSError, subprocess.SubprocessError) as error:
            self._record(f"alert notifier failed ({type(error).__name__}: {error})")
        if self.hc_target:
            try:
                ok = self.hc_sender(self.hc_target, f"{stamp} {message}")
            except (OSError, subprocess.SubprocessError) as error:
                self._record(f"hc alert to `{self.hc_target}` failed ({type(error).__name__}: {error})")
            else:
                if ok is False:
                    self._record(f"hc alert to `{self.hc_target}` failed")

    def alarm(self, message: str) -> None:
        """Record and alert an operational alarm without triggering autofix or stopping the run."""
        self.event(f"ALARM: {message}", alert=True)

    def _attempt_env(self, run: str | None = None) -> dict[str, str]:
        return expand_env_for_run(self.env, self.attempt if run is None else run)

    def _effective_heartbeat_file(self) -> str | None:
        if self.heartbeat_file is not None:
            return container_path_to_vm_path(self.heartbeat_file.replace("{run}", self.attempt))
        attempt_env = self._attempt_env()
        if attempt_env.get("ABACUS_6A_SENTINEL") == "1":
            raw_root = attempt_env.get("ABACUS_6A_ROOT", "").strip()
            if raw_root:
                return f"{container_path_to_vm_path(raw_root.rstrip('/'))}/sentinel-records/heartbeat.json"
        return None

    def _effective_records_root(self) -> str | None:
        raw_root = self._attempt_env().get("ABACUS_6A_ROOT", "").strip()
        return container_path_to_vm_path(raw_root) if raw_root else None

    def _probe(self) -> Probe | None:
        return self.box.probe(self.attempt, self._effective_heartbeat_file(), self._effective_records_root())

    def _sync_poll(self, *, live: bool) -> bool:
        if self.sync_dir is None:
            return True
        result: SyncResult = self.box.sync(self.attempt, self.sync_dir / self.attempt, live=live)
        if not live and not result.ok:
            for delay in self.retry_backoffs:
                self.sleep(delay)
                result = self.box.sync(self.attempt, self.sync_dir / self.attempt, live=False)
                if result.ok:
                    break
        if result.ok:
            self._sync_alarmed = False
            self.event(f"sync `{self.attempt}` OK ({result.files_checked} files verified)")
            return True
        detail = _format_sync_failure(result)
        if not live or not self._sync_alarmed:
            self._sync_alarmed = True
            self.alarm(f"sync `{self.attempt}` MISMATCH ({detail})")
        else:
            self.event(f"sync `{self.attempt}` MISMATCH ({detail})")
        return False

    def _check_credit(self) -> None:
        status: CreditStatus | None = self.box.credit_status()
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
        for delay in self.retry_backoffs:
            if status:
                break
            self.sleep(delay)
            status = self.box.status()
        return status.get("actual_status"), status.get("spend_usd"), status.get("hourly_usd")

    def _fetch_attempt(self) -> bool:
        if self.box.fetch(self.attempt):
            return True
        for delay in self.retry_backoffs:
            self.sleep(delay)
            if self.box.fetch(self.attempt):
                return True
        return False

    def start(self, run: str) -> bool:
        self.attempt = run
        attempt_env = self._attempt_env(run)
        if self.box.launch(run, attempt_env, self.max_hours, mps=self.mps):
            mps_tag = " (mps)" if self.mps else ""
            verb = "adopted" if self.box.last_launch_adopted else "launched"
            self.event(f"{verb} `{run}`{mps_tag} with {attempt_env or 'no ABACUS_6A_ settings'}")
            return True
        detail = self.box.last_launch_error
        suffix = f" ({detail})" if detail else ""
        self.alarm(f"could not launch `{run}`{suffix}")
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
        expect_heartbeat = self._effective_heartbeat_file() is not None
        mps_passed = False
        mps_deadline_alarmed = False
        mps_waiting_logged = False
        first_record_at: float | None = None
        self._last_sync_ok = True
        while True:
            self.sleep(self.interval)
            self._check_credit()
            probe = self._probe()
            if probe is None:
                misses += 1
                actual, _, _ = self.spend()
                known_stopped = actual in TERMINAL_STOPPED_STATUSES
                if known_stopped or misses >= UNREACHABLE_LIMIT:
                    self.event(f"box unreachable ({actual or 'status unknown'}, {misses} polls)", alert=True)
                    return actual or "unknown"
                continue
            misses = 0
            self._last_sync_ok = self._sync_poll(live=(probe.timing is None and probe.alive))
            if probe.timing is not None:
                return probe.timing, probe.tail, stalled
            if not probe.alive:  # the launcher died, or the stop finished, without writing timing.json
                return {"exit_code": None}, probe.tail, True
            now = self.clock()
            elapsed = now - started
            if probe.has_records and first_record_at is None:
                first_record_at = now
            if self.mps and not mps_passed and (first_record_at is not None or elapsed >= self.mps_check_delay_seconds):
                ok, detail = self.box.mps_check(self.attempt)
                if ok:
                    mps_passed = True
                    self.event(f"`{self.attempt}` mps-check OK: {detail}")
                elif first_record_at is None:
                    if not mps_waiting_logged:
                        mps_waiting_logged = True
                        self.event(f"`{self.attempt}` mps-check waiting for first record: {detail}")
                elif now - first_record_at >= self.mps_check_deadline_seconds and not mps_deadline_alarmed:
                    mps_deadline_alarmed = True
                    self.alarm(f"`{self.attempt}` mps-check FAILED (not every GPU has MPS): {detail}")
                else:
                    self.event(f"`{self.attempt}` mps-check pending: {detail}")
            if probe.heartbeat_age_seconds is None:
                heartbeat_alarmed = False
                if (
                    expect_heartbeat
                    and not heartbeat_missing_alarmed
                    and elapsed > self.heartbeat_grace_minutes * 60
                ):
                    elapsed_min = elapsed / 60.0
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
        except Exception as error:  # noqa: BLE001  # slop-ok: swallowed-exception the alert is the point
            self.event(f"watcher crashed ({type(error).__name__}: {error}); box left up{self.note}", alert=True)
            return "halt"

    def affordable(self, budget: Budget) -> bool:
        _, spend, hourly = self.spend()
        if self.hourly_cap_usd is not None and hourly is not None and hourly > self.hourly_cap_usd:
            self.event(
                f"hourly rate ${hourly:.2f}/h exceeds cap ${self.hourly_cap_usd:.2f}/h; box left up{self.note}",
                alert=True,
            )
            return False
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
        if self.hourly_cap_usd is not None and hourly > self.hourly_cap_usd:
            self.event(
                f"hourly rate ${hourly:.2f}/h exceeds cap ${self.hourly_cap_usd:.2f}/h; not launching",
                alert=True,
            )
            return "halt"
        budget = Budget.start(spend, hourly, self.max_hours, self.extra_usd, self.total_cap_usd)
        if not budget.allows_another(spend):
            if self.total_cap_usd is not None and hourly > 0:
                allowed_hours = (self.total_cap_usd - spend) / hourly
                self.event(
                    f"--max-hours {self.max_hours:g} exceeds remaining cap ({allowed_hours:.2f} h left at "
                    f"${hourly:.2f}/h under ${self.total_cap_usd:.2f} cap); not launching",
                    alert=True,
                )
            else:
                self.event(
                    f"spend ${spend:.2f} plus worst-case ${budget.attempt_worst_usd:.2f} exceeds "
                    f"ceiling ${budget.ceiling_usd:.2f}; not launching",
                    alert=True,
                )
            return "halt"
        self.event(f"watching `{self.run}`: box {actual}, spend ${spend:.2f}, ceiling ${budget.ceiling_usd:.2f}")
        if not self.start(self.run):
            return "halt"
        while True:
            finished = self.wait()
            fetched = True
            if isinstance(finished, str):
                if finished not in TERMINAL_STOPPED_STATUSES:  # never shown dead: restaging would start a second run beside it
                    state = "on a running box" if finished == "running" else f"with {finished} box status"
                    self.event(f"`{self.attempt}` unreachable {state}; halted, box left up{self.note}", alert=True)
                    return "halt"
                category, tail, restart, copied = "infra", "", True, ""
            else:
                timing, tail, stalled = finished
                category, restart = classify(timing, tail, stalled=stalled), False
                fetched = self._fetch_attempt()
                copied = "outputs copied back" if fetched else "outputs NOT copied back"
                self.event(
                    f"`{self.attempt}` ended: {category}, exit {timing.get('exit_code')}, {copied}",
                    alert=(category == "infra"),
                )
            _, spend, _ = self.spend()
            mps_cause = (
                mps_failure_cause(tail, under_mps=True)
                if (category == "infra" and self.mps and self.mps_fallback)
                else None
            )
            can_mps_fallback = mps_cause is not None and budget.allows_another(spend)
            action = decide(category, self.used, self.caps, budget, spend)
            if action == "halt" and can_mps_fallback:
                action = "relaunch"
            if action == "finish":
                label = " (PROVISIONAL: includes an unreviewed autofix)" if self.provisional else ""
                if not fetched:
                    self.alarm(f"`{self.attempt}` succeeded{label}; {copied}; box left up{self.note}")
                    return "halt"
                if not self._last_sync_ok:
                    self.alarm(
                        f"`{self.attempt}` succeeded{label}; {copied}, but final off-box sync failed; "
                        f"box left up{self.note}"
                    )
                    return "success"
                self.event(f"`{self.attempt}` succeeded{label}; {copied}; box left up{self.note}", alert=True)
                return "success"
            if action == "halt":
                shown = "unknown" if spend is None else f"${spend:.2f}"
                self.event(f"halted after `{self.attempt}` ({category}); spend {shown}; box left up{self.note}", alert=True)
                return "halt"
            if action == "relaunch":
                self.used.infra += 1
                if can_mps_fallback:
                    self.mps = False
                    self.env = {key: value for key, value in self.env.items() if key != "ABACUS_MPS_PIPE_PREFIX"}
                    self.alarm(f"MPS disabled after {mps_cause}; relaunching without MPS")
                if restart and not self.box.restage(provisional=self.provisional):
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
            active_config = self.box.config if self.box.config is not None else CONFIG
            sha = json.loads(active_config.read_text(encoding="utf-8"))["source_sha"] if active_config.exists() else ""
            fix = self.fixer(self.run, self.used.fixes, sha, self.outputs_dir / self.attempt, tail, self.fix_model)
            if fix is None:
                self.event("autofix produced no pushed fix; see the DIAGNOSIS and claude logs", alert=True)
                return "halt"
            if self.set_sha is set_source_sha:
                fix_config = set_source_sha(fix, self.attempt, box=self.box.box, config=active_config)
            else:
                fix_config = self.set_sha(fix, self.attempt)
            self.box.config = fix_config
            self.provisional = True
            self.note = f"; {fix_config.name} (from instance.json) now points at fix {fix[:7]}"
            if not self.affordable(budget):
                return "halt"
            if not self.box.restage(provisional=True):
                self.event(f"restaging fix {fix[:7]} failed{self.note}", alert=True)
                return "halt"
            if not self.affordable(budget):
                return "halt"
            self.event(f"autofix pushed {fix[:7]}; box restaged")
            if not self.start(f"{self.run}-autofix{self.used.fixes}"):
                return "halt"


def parse_env(pairs: list[str]) -> dict[str, str]:
    allowed = set(_serve_notebook.FORWARDED_VARS)
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not (ENV_KEY.fullmatch(key) or key in allowed):
            names = ", ".join(_serve_notebook.FORWARDED_VARS)
            raise argparse.ArgumentTypeError(
                f"--env takes {FORWARDED_PREFIX}NAME=VALUE or one of ({names}), not {pair!r}"
            )
        env[key] = value
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run name; attempts add -retryN or -autofixN")
    parser.add_argument(
        "--env", action="append", default=[], metavar="ABACUS_6A_NAME=VALUE",
        help="repeatable KEY=VALUE (ABACUS_6A_* or serve_notebook.FORWARDED_VARS); "
             "{run} expands per attempt, e.g. --env ABACUS_6A_ROOT=/outputs/{run}/root",
    )
    parser.add_argument("--max-hours", type=float, required=True, help="per-attempt deadline")
    parser.add_argument(
        "--allow-over-max-runtime", action="store_true",
        help="allow --max-hours above configured rental.max_runtime_hours",
    )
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
    parser.add_argument("--mps", action="store_true", default=False, help="pass --mps to serve_notebook --execute on every launch")
    parser.add_argument(
        "--no-mps-fallback", action="store_true", default=False,
        help="do not disable MPS and relaunch after an MPS infra failure",
    )
    parser.add_argument(
        "--mps-check-delay-seconds", type=float, default=MPS_CHECK_DELAY_SECONDS,
        help="seconds after launch before polling mps-check if no job/sentinel records exist yet",
    )
    parser.add_argument(
        "--mps-check-deadline-seconds", type=float, default=MPS_CHECK_DEADLINE_SECONDS,
        help="alarm if mps-check has still not passed this many seconds after the first record appears",
    )
    parser.add_argument("--fix-model", default="sonnet")
    parser.add_argument("--log", type=Path, help="Markdown event log (default vast-outputs[/<box>]/<run>.watch.md)")
    args = parser.parse_args(argv)
    if not RUN_NAME.fullmatch(args.run):
        parser.error("--run must be 1-48 letters, digits, dots, underscores or hyphens")
    if args.box is not None and not SAFE_BOX_LABEL.fullmatch(args.box):
        parser.error("--box must contain 1-63 letters, digits, dots, underscores, or hyphens")
    for flag, value in (
        ("--max-hours", args.max_hours),
        ("--interval", args.interval),
        ("--stall-minutes", args.stall_minutes),
        ("--heartbeat-max-age-minutes", args.heartbeat_max_age_minutes),
        ("--heartbeat-grace-minutes", args.heartbeat_grace_minutes),
        ("--mps-check-delay-seconds", args.mps_check_delay_seconds),
        ("--mps-check-deadline-seconds", args.mps_check_deadline_seconds),
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{flag} must be a finite positive number")
    if not math.isfinite(args.extra_usd) or args.extra_usd < 0:
        parser.error("--extra-usd must be a finite non-negative number")
    eff_hourly = args.max_hourly_usd if args.max_hourly_usd is not None else (os.environ.get(ENV_MAX_HOURLY_USD, "").strip() or None)
    eff_total = args.max_total_usd if args.max_total_usd is not None else (os.environ.get(ENV_MAX_TOTAL_USD, "").strip() or None)
    max_runtime = None if args.allow_over_max_runtime else configured_max_runtime_hours()
    if max_runtime is not None and args.max_hours > max_runtime:
        parser.error(
            f"--max-hours ({args.max_hours:g}) exceeds configured max_runtime_hours ({max_runtime:g}); "
            "pass --allow-over-max-runtime to override"
        )
    try:
        env = parse_env(args.env)
        validate_workers_env(env)
        total_cap = configured_total_cap(
            max_total_usd=eff_total, no_price_ceiling=args.no_price_ceiling, require_config=True
        )
        hourly_cap = configured_hourly_cap(max_hourly_usd=eff_hourly, no_price_ceiling=args.no_price_ceiling)
    except (argparse.ArgumentTypeError, ValueError) as error:
        parser.error(str(error))
    outputs_root = default_outputs_root()
    outputs_dir = outputs_root / args.box if args.box else outputs_root
    default_sync_dir = outputs_root / "sync" / args.box if args.box else outputs_root / "sync"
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
        fix_model=args.fix_model, total_cap_usd=total_cap, hourly_cap_usd=hourly_cap,
        mps=args.mps, mps_fallback=not args.no_mps_fallback,
        mps_check_delay_seconds=args.mps_check_delay_seconds,
        mps_check_deadline_seconds=args.mps_check_deadline_seconds,
    )
    return 0 if watcher.watch() == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
