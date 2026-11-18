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
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable


VAST_DIR = Path(__file__).resolve().parent
REPO_ROOT = VAST_DIR.parents[1]
CONFIG = Path(os.environ.get("ABACUS_VAST_CONFIG", REPO_ROOT / "infra" / "vast" / "instance.json"))
STATE_FILE = Path.home() / ".abacus" / "vast" / "vast-instance.json"
OPERATOR = os.environ.get("ABACUS_VAST_OPERATOR", "abacus")
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}")  # serve_notebook allows 64; we add suffixes
FORWARDED_PREFIX = "ABACUS_6A_"
SSH_OPTS = ["-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

INFRA_PATTERNS = (
    "CUDA out of memory", "OutOfMemoryError", "CUDA error: out of memory",
    "DeadKernelError", "Kernel died", "kernel died", "Killed",
)
OOM_PATTERNS = INFRA_PATTERNS[:3]
UNREACHABLE_LIMIT = 6  # consecutive polls without SSH while the box reports running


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
    """The ceiling is the spend at watch start, one attempt's worst case, and the approved extra."""

    ceiling_usd: float
    attempt_worst_usd: float

    @classmethod
    def start(cls, spend_usd: float, hourly_usd: float, max_hours: float, extra_usd: float) -> "Budget":
        worst = hourly_usd * max_hours
        return cls(ceiling_usd=spend_usd + worst + extra_usd, attempt_worst_usd=worst)

    def allows_another(self, spend_usd: float | None) -> bool:
        """An unknown spend never allows another attempt."""
        return spend_usd is not None and spend_usd + self.attempt_worst_usd <= self.ceiling_usd


@dataclass
class Caps:
    infra_retries: int = 2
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
PROBE_PY = r'''import json, os, subprocess, sys
run = sys.argv[1]
d = os.path.expanduser("~/abacus/outputs/" + run)
out = {"timing": None, "log_size": 0, "tail": ""}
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


class Box:
    """The real VM, reached through session.sh, manage.py, vastai and ssh."""

    def __init__(self, runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> None:
        self.run_cmd = runner
        self.host = ""
        self.port = ""

    def _ok(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return self.run_cmd(command, check=False, capture_output=True, text=True, **kwargs)

    def status(self) -> dict[str, Any]:
        result = self._ok([sys.executable, str(VAST_DIR / "manage.py"), "status", "--config", str(CONFIG)], timeout=120)
        if result.returncode != 0:
            return {}
        value = json.loads(result.stdout)
        return {
            "actual_status": value.get("actual_status"),
            "spend_usd": (value.get("cost_visibility") or {}).get("estimated_spend_usd"),
            "hourly_usd": value.get("listed_hourly_usd"),
        }

    def resolve(self) -> bool:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        result = self._ok([os.environ.get("VASTAI_BIN", "vastai"), "ssh-url", str(state["instance_id"])], timeout=60)
        match = re.search(r"ssh://[^@]*@([A-Za-z0-9.-]+):([0-9]+)", result.stdout)
        if result.returncode != 0 or not match:
            return False
        self.host, self.port = match.group(1), match.group(2)
        return True

    def ssh(self, remote: str, *, stdin: str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        command = ["ssh", *SSH_OPTS, "-p", self.port, f"{OPERATOR}@{self.host}", remote]
        return self._ok(command, input=stdin, timeout=timeout)

    def probe(self, run: str) -> Probe | None:
        if not self.resolve():
            return None
        try:
            result = self.ssh(f"python3 - {shlex.quote(run)}", stdin=PROBE_PY)
        except subprocess.TimeoutExpired:
            return None
        if result.returncode != 0:
            return None
        value = json.loads(result.stdout)
        return Probe(value["timing"], value["log_size"], value["tail"], value["alive"])

    def launch(self, run: str, env: dict[str, str], max_hours: float) -> bool:
        return self.resolve() and self.ssh(launch_script(run, env, max_hours)).returncode == 0

    def stop_container(self, run: str) -> None:
        self.ssh(f"docker stop --time 60 abacus-run-{shlex.quote(run)}", timeout=180)

    def fetch(self, run: str) -> bool:
        result = self._ok(["bash", str(VAST_DIR / "session.sh"), "fetch", "--run", run], timeout=3600)
        return result.returncode == 0

    def restage(self) -> bool:
        """Restart a stopped box if needed, stage source_sha, run setup and preflight (session.sh up)."""
        result = self._ok(["bash", str(VAST_DIR / "session.sh"), "up", "--yes", "--budget-reviewed"], timeout=7200)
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
4. Commit, then `git push -u origin {branch}`. Push only this branch. Do not open a PR.

Never: push to or edit any other branch, use `git stash`, pass `--no-verify`, set
ABACUS_SKIP_PUSH_GATE, edit docs/preregistration.FROZEN.md, hand-patch a manifest, or re-pin
EDGES_DIGEST. If you cannot find the root cause with confidence, commit nothing and write your
diagnosis to {diagnosis} instead. A run on this fix is provisional until a teammate reviews it.
"""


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
                 "--allowedTools", "Bash,Read,Edit,Write,Glob,Grep,Skill"],
                cwd=tree, check=False, stdout=log, stderr=subprocess.STDOUT, timeout=3 * 3600,
            )
        except subprocess.TimeoutExpired:
            return None
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    remote = subprocess.run(["git", "-C", str(tree), "ls-remote", "origin", f"refs/heads/{branch}"],
                            capture_output=True, text=True).stdout.split()
    descends = subprocess.run(["git", "-C", str(tree), "merge-base", "--is-ancestor", sha, head]).returncode == 0
    if head == sha or not descends or not remote or remote[0] != head:
        return None
    return head


def set_source_sha(sha: str) -> None:
    """Point the operator config at the fix commit, keeping the original beside it once."""
    backup = CONFIG.with_name(CONFIG.name + ".pre-autofix")
    if not backup.exists():
        shutil.copy2(CONFIG, backup)
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    value["source_sha"] = sha
    CONFIG.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def notify(message: str) -> None:
    if shutil.which("osascript"):
        script = f"display notification {json.dumps(message)} with title \"Abacus run\""
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)


@dataclass
class Watcher:
    run: str
    env: dict[str, str]
    max_hours: float
    box: Any
    log_path: Path
    caps: Caps = field(default_factory=Caps)
    extra_usd: float = 50.0
    interval: float = 300.0
    stall_minutes: float = 45.0
    outputs_dir: Path = REPO_ROOT / "vast-outputs"
    fix_model: str = "sonnet"
    fixer: Callable[..., str | None] = default_fixer
    set_sha: Callable[[str], None] = set_source_sha
    notifier: Callable[[str], None] = notify
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    used: Used = field(default_factory=Used)
    attempt: str = ""
    provisional: bool = False

    def event(self, message: str, *, alert: bool = False) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"- {stamp} {message}\n")
        print(f"{stamp} {message}", flush=True)
        if alert:
            self.notifier(message)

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

    def wait(self) -> tuple[dict[str, Any], str, bool] | None:
        """Poll until the attempt writes timing.json; None when the box cannot be reached."""
        last_size, last_change, stalled, misses = -1, self.clock(), False, 0
        while True:
            self.sleep(self.interval)
            probe = self.box.probe(self.attempt)
            if probe is None:
                misses += 1
                actual, _, _ = self.spend()
                if actual != "running" or misses >= UNREACHABLE_LIMIT:
                    self.event(f"box unreachable ({actual or 'status unknown'}, {misses} polls)", alert=True)
                    return None
                continue
            misses = 0
            if probe.timing is not None:
                return probe.timing, probe.tail, stalled
            if probe.log_size != last_size:
                last_size, last_change = probe.log_size, self.clock()
            elif not stalled and (not probe.alive or self.clock() - last_change > self.stall_minutes * 60):
                if not probe.alive:  # the launcher died without writing timing.json (e.g. a reboot)
                    return {"exit_code": None}, probe.tail, True
                self.event(f"`{self.attempt}`: notebook.log unchanged for {self.stall_minutes:.0f} min; stopping it")
                self.box.stop_container(self.attempt)
                stalled = True

    def loop(self) -> str:
        actual, spend, hourly = self.spend()
        if spend is None or hourly is None:
            self.event(f"spend or hourly rate unknown (box {actual}); not launching", alert=True)
            return "halt"
        budget = Budget.start(spend, hourly, self.max_hours, self.extra_usd)
        self.event(f"watching `{self.run}`: box {actual}, spend ${spend:.2f}, ceiling ${budget.ceiling_usd:.2f}")
        if not self.start(self.run):
            return "halt"
        while True:
            finished = self.wait()
            if finished is None:
                category, tail = "infra", ""
                restart = True
            else:
                timing, tail, stalled = finished
                category, restart = classify(timing, tail, stalled=stalled), False
                fetched = self.box.fetch(self.attempt)
                self.event(f"`{self.attempt}` ended: {category}, exit {timing.get('exit_code')}, "
                           f"outputs {'copied back' if fetched else 'NOT copied back'}")
            _, spend, _ = self.spend()
            action = decide(category, self.used, self.caps, budget, spend)
            if action == "finish":
                label = " (PROVISIONAL: includes an unreviewed autofix)" if self.provisional else ""
                self.event(f"`{self.attempt}` succeeded{label}; box left up", alert=True)
                return "success"
            if action == "halt":
                shown = "unknown" if spend is None else f"${spend:.2f}"
                self.event(f"halted after `{self.attempt}` ({category}); spend {shown}; box left up", alert=True)
                return "halt"
            if action == "relaunch":
                self.used.infra += 1
                if restart and not self.box.restage():
                    self.event("restarting and restaging the box failed", alert=True)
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
            self.set_sha(fix)
            self.provisional = True
            if not self.box.restage():
                self.event(f"restaging fix {fix[:7]} failed", alert=True)
                return "halt"
            self.event(f"autofix pushed {fix[:7]}; box restaged")
            if not self.start(f"{self.run}-autofix{self.used.fixes}"):
                return "halt"


def parse_env(pairs: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.startswith(FORWARDED_PREFIX):
            raise argparse.ArgumentTypeError(f"--env takes {FORWARDED_PREFIX}NAME=VALUE, not {pair!r}")
        env[key] = value
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run name; attempts add -retryN or -autofixN")
    parser.add_argument("--env", action="append", default=[], metavar="ABACUS_6A_NAME=VALUE")
    parser.add_argument("--max-hours", type=float, required=True, help="per-attempt deadline")
    parser.add_argument("--extra-usd", type=float, default=50.0, help="spend allowed beyond one attempt's worst case")
    parser.add_argument("--infra-retries", type=int, default=2)
    parser.add_argument("--code-fixes", type=int, default=1)
    parser.add_argument("--interval", type=float, default=300.0, help="seconds between polls")
    parser.add_argument("--stall-minutes", type=float, default=45.0, help="setup alone idles ~30 min")
    parser.add_argument("--fix-model", default="sonnet")
    parser.add_argument("--log", type=Path, help="Markdown event log (default vast-outputs/<run>.watch.md)")
    args = parser.parse_args(argv)
    if not RUN_NAME.fullmatch(args.run):
        parser.error("--run must be 1-48 letters, digits, dots, underscores or hyphens")
    if args.max_hours <= 0:
        parser.error("--max-hours must be positive")
    try:
        env = parse_env(args.env)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    watcher = Watcher(
        run=args.run, env=env, max_hours=args.max_hours, box=Box(),
        log_path=args.log or REPO_ROOT / "vast-outputs" / f"{args.run}.watch.md",
        caps=Caps(args.infra_retries, args.code_fixes), extra_usd=args.extra_usd,
        interval=args.interval, stall_minutes=args.stall_minutes, fix_model=args.fix_model,
    )
    return 0 if watcher.loop() == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
