from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest
import unittest.mock

from _vast_helpers import load_script


ROOT = Path(__file__).resolve().parents[2]
watch = load_script(ROOT / "scripts/vast/watch_run.py", "vast_watch_run")

OK = {"exit_code": 0}
TRACEBACK = "Traceback (most recent call last):\n  ...\nabacus_core.contracts.ContractViolation: fold 39 missing\n"
OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"


class ClassifyTests(unittest.TestCase):
    def test_categories(self) -> None:
        self.assertEqual(watch.classify(OK, ""), "success")
        self.assertEqual(watch.classify({"exit_code": 1}, OOM), "infra")
        self.assertEqual(watch.classify({"exit_code": 137}, "Killed\n"), "infra")
        self.assertEqual(watch.classify({"exit_code": 1}, "nbclient DeadKernelError: Kernel died\n"), "infra")
        self.assertEqual(watch.classify({"exit_code": 1}, TRACEBACK), "code")
        self.assertEqual(watch.classify({"exit_code": 3}, "nothing recognisable"), "code")
        self.assertEqual(watch.classify({"exit_code": 124, "timed_out": True}, TRACEBACK), "halt")
        self.assertEqual(watch.classify({"exit_code": 1}, TRACEBACK, stalled=True), "infra")
        for tail in ("OSError: [Errno 28] No space left on device", "CUDA error: unspecified launch failure",
                     "torch.distributed.DistBackendError: NCCL error"):
            self.assertEqual(watch.classify({"exit_code": 1}, tail), "infra", tail)

    def test_oom_halves_workers_down_to_one(self) -> None:
        self.assertTrue(watch.is_oom(OOM))
        self.assertFalse(watch.is_oom("Killed"))
        self.assertEqual(watch.halved_workers({"ABACUS_6A_WORKERS": "4"})["ABACUS_6A_WORKERS"], "2")
        self.assertEqual(watch.halved_workers({"ABACUS_6A_WORKERS": "1"})["ABACUS_6A_WORKERS"], "1")
        self.assertEqual(watch.halved_workers({})["ABACUS_6A_WORKERS"], "2")


class DecideTests(unittest.TestCase):
    def setUp(self) -> None:
        # Spend $10 at start, $2/h for 5 h per attempt, $50 extra: ceiling $70, one attempt $10.
        self.budget = watch.Budget.start(10.0, 2.0, 5.0, 50.0)
        self.caps = watch.Caps(infra_retries=2, code_fixes=1)

    def test_ceiling(self) -> None:
        self.assertEqual(self.budget.ceiling_usd, 70.0)
        self.assertTrue(self.budget.allows_another(60.0))
        self.assertFalse(self.budget.allows_another(60.01))
        self.assertFalse(self.budget.allows_another(None))

    def test_ceiling_never_exceeds_the_configured_total_cap(self) -> None:
        self.assertEqual(watch.Budget.start(10.0, 2.0, 5.0, 50.0, total_cap_usd=40.0).ceiling_usd, 40.0)
        self.assertEqual(watch.Budget.start(10.0, 2.0, 5.0, 50.0, total_cap_usd=None).ceiling_usd, 70.0)

    def test_actions(self) -> None:
        decide = watch.decide
        self.assertEqual(decide("success", watch.Used(), self.caps, self.budget, 999.0), "finish")
        self.assertEqual(decide("infra", watch.Used(infra=1), self.caps, self.budget, 20.0), "relaunch")
        self.assertEqual(decide("infra", watch.Used(infra=2), self.caps, self.budget, 20.0), "halt")
        self.assertEqual(decide("code", watch.Used(), self.caps, self.budget, 20.0), "fix")
        self.assertEqual(decide("code", watch.Used(fixes=1), self.caps, self.budget, 20.0), "halt")
        self.assertEqual(decide("infra", watch.Used(), self.caps, self.budget, 61.0), "halt")
        self.assertEqual(decide("code", watch.Used(), self.caps, self.budget, None), "halt")
        self.assertEqual(decide("halt", watch.Used(), self.caps, self.budget, 20.0), "halt")


class LaunchAndArgumentTests(unittest.TestCase):
    def test_launch_line_is_detached_and_quoted(self) -> None:
        line = watch.launch_script("run-1", {"ABACUS_6A_FREEZE": "/outputs/a b;rm -rf ~"}, 6.0)
        self.assertIn("nohup setsid python3 scripts/vast/serve_notebook.py", line)
        self.assertIn("--execute run-1 --max-hours 6.0", line)
        self.assertIn("ABACUS_6A_FREEZE='/outputs/a b;rm -rf ~'", line)
        self.assertTrue(line.rstrip().endswith("&"))

    def test_only_forwarded_settings_are_accepted(self) -> None:
        self.assertEqual(watch.parse_env(["ABACUS_6A_FULL=1"]), {"ABACUS_6A_FULL": "1"})
        for bad in ("PATH=/x", "ABACUS_6A_FULL", "LD_PRELOAD=x", "ABACUS_6A_X;touch /tmp/p=1", "ABACUS_6A_ =1"):
            with self.assertRaises(Exception):
                watch.parse_env([bad])

    def test_run_name_leaves_room_for_suffixes(self) -> None:
        self.assertIsNone(watch.RUN_NAME.fullmatch("x" * 49))
        self.assertTrue(watch.RUN_NAME.fullmatch("x" * 48))


class ProbeScriptTests(unittest.TestCase):
    def run_probe(self, home: Path, bin_dir: str = "empty-bin") -> dict:
        env = {"HOME": str(home), "PATH": str(home / bin_dir)}
        result = subprocess.run([sys.executable, "-", "run-1"], input=watch.PROBE_PY, capture_output=True,
                                text=True, env=env, check=True)
        return json.loads(result.stdout)

    def test_probe_reads_timing_and_tails_without_docker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            run = home / "abacus/outputs/run-1"
            run.mkdir(parents=True)
            (run / "notebook.log").write_text("cell 3/9 start\n" + TRACEBACK, encoding="utf-8")
            (run / "run.log").write_text("container says hi\n", encoding="utf-8")
            value = self.run_probe(home)
            self.assertIsNone(value["timing"])
            self.assertFalse(value["alive"])
            self.assertEqual(value["log_size"], (run / "notebook.log").stat().st_size)
            self.assertIn("ContractViolation", value["tail"])
            self.assertIn("container says hi", value["tail"])
            (run / "timing.json").write_text(json.dumps({"exit_code": 0}), encoding="utf-8")
            self.assertEqual(self.run_probe(home)["timing"], {"exit_code": 0})

    def test_probe_sums_the_run_container_cpu_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "bin").mkdir()
            docker = home / "bin" / "docker"
            docker.write_text('#!/bin/sh\n[ "$1" = top ] && [ "$2" = abacus-run-run-1 ] && '
                              'printf "TIME\\n00:01:30\\n1-00:00:10\\n02:00\\n" && exit 0\n'
                              '[ "$1" = ps ] && echo abc123\n', encoding="utf-8")
            docker.chmod(0o755)
            value = self.run_probe(home, "bin")
            self.assertEqual(value["cpu_seconds"], 90 + 86410 + 120)
            self.assertTrue(value["alive"])


class BoxTests(unittest.TestCase):
    def runner(self, stdout: str, code: int = 0):
        def run(command, **kwargs):
            self.commands.append(command)
            return subprocess.CompletedProcess(command, code, stdout, "")
        self.commands: list = []
        return run

    def test_status_keeps_an_unknown_spend_unknown(self) -> None:
        value = {"actual_status": "running", "listed_hourly_usd": 0.5, "cost_visibility": {"estimated_spend_usd": None}}
        box = watch.Box(self.runner(json.dumps(value)))
        self.assertEqual(box.status(), {"actual_status": "running", "spend_usd": None, "hourly_usd": 0.5})
        self.assertEqual(watch.Box(self.runner("", code=2)).status(), {})

    def test_resolve_reads_host_and_port_every_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(self.runner("ssh://root@203.0.113.7:2222\n"))
                self.assertTrue(box.resolve())
                self.assertEqual((box.host, box.port), ("203.0.113.7", "2222"))
                self.assertEqual(self.commands[-1][-2:], ["ssh-url", "123"])
                box.run_cmd = self.runner("ssh://root@198.51.100.9:4444\n")
                self.assertTrue(box.resolve())
                self.assertEqual((box.host, box.port), ("198.51.100.9", "4444"))
                box.run_cmd = self.runner("no url here")
                self.assertFalse(box.resolve())


class BoxFailureTests(unittest.TestCase):
    """A hung or failing helper command must never raise out of Box: the watcher would die silently."""

    def raising(self, error: BaseException):
        def run(command, **kwargs):
            raise error
        return run

    def test_helper_timeouts_and_missing_tools_are_failures_not_crashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                for error in (subprocess.TimeoutExpired(["x"], 60), FileNotFoundError("vastai")):
                    box = watch.Box(self.raising(error))
                    box.host, box.port = "203.0.113.7", "22"
                    self.assertEqual(box.status(), {})
                    self.assertFalse(box.resolve())
                    self.assertIsNone(box.probe("run-1"))
                    self.assertFalse(box.launch("run-1", {}, 1.0))
                    self.assertFalse(box.fetch("run-1"))
                    self.assertFalse(box.restage())
                    box.stop_container("run-1")

    def test_garbled_output_and_missing_state_are_failures(self) -> None:
        def run(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, "warning: not json\n", "")
        box = watch.Box(run)
        self.assertEqual(box.status(), {})
        with unittest.mock.patch.object(watch, "STATE_FILE", Path("/nonexistent/state.json")):
            self.assertFalse(box.resolve())


class SetSourceShaTests(unittest.TestCase):
    def test_backup_is_per_run_and_the_write_is_whole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "instance.json"
            config.write_text(json.dumps({"source_sha": "a" * 40}), encoding="utf-8")
            stale = Path(tmp) / "instance.json.pre-autofix-run-1"
            with unittest.mock.patch.object(watch, "CONFIG", config):
                backup = watch.set_source_sha("b" * 40, "run-2")
                self.assertEqual(backup, Path(tmp) / "instance.json.pre-autofix-run-2")
                self.assertEqual(json.loads(backup.read_text())["source_sha"], "a" * 40)
                self.assertEqual(json.loads(config.read_text())["source_sha"], "b" * 40)
                self.assertFalse(stale.exists())
                self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                                 ["instance.json", "instance.json.pre-autofix-run-2"])


class FakeBox:
    """Each attempt plays a scripted list of probes; None is an unreachable poll."""

    def __init__(self, attempts: list[list], *, spend: float | None = 10.0, actual: str = "running") -> None:
        self.attempts = attempts
        self.spend = spend
        self.actual = actual
        self.launched: list[tuple[str, dict]] = []
        self.calls: list[str] = []
        self.restage_ok = True
        self.fetch_ok = True

    def status(self) -> dict:
        return {"actual_status": self.actual, "spend_usd": self.spend, "hourly_usd": 2.0}

    def launch(self, run: str, env: dict, max_hours: float) -> bool:
        self.launched.append((run, dict(env)))
        self.script = list(self.attempts.pop(0)) if self.attempts else []
        return True

    def probe(self, run: str):
        step = self.script.pop(0) if self.script else watch.Probe(OK, 1, "", False)
        return step

    def stop_container(self, run: str) -> None:
        self.calls.append(f"stop {run}")

    def fetch(self, run: str) -> bool:
        self.calls.append(f"fetch {run}")
        return self.fetch_ok

    def restage(self) -> bool:
        self.calls.append("restage")
        self.actual = "running"
        return self.restage_ok


def done(timing: dict, tail: str = "") -> object:
    return watch.Probe(timing, 10, tail, False)


def running(size: int, cpu: float = 0.0) -> object:
    return watch.Probe(None, size, "", True, cpu)


class WatcherTests(unittest.TestCase):
    def make(self, box: FakeBox, **kwargs) -> Any:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.alerts: list[str] = []
        self.now = [0.0]
        self.fixes: list[tuple] = []
        self.shas: list[str] = []
        fix_result = kwargs.pop("fix_result", "f" * 40)

        def sleep(seconds: float) -> None:
            self.now[0] += seconds

        def fixer(*args):
            self.fixes.append(args)
            return fix_result

        defaults = dict(
            run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, box=box, log_path=self.tmp / "watch.md",
            outputs_dir=self.tmp, fixer=fixer, set_sha=lambda sha, run: self.shas.append(sha) or self.tmp / "bak",
            notifier=self.alerts.append,
            sleep=sleep, clock=lambda: self.now[0], interval=300.0, stall_minutes=45.0,
        )
        defaults.update(kwargs)
        return watch.Watcher(**defaults)

    def log(self) -> str:
        return (self.tmp / "watch.md").read_text(encoding="utf-8")

    def test_success_copies_back_and_alerts(self) -> None:
        box = FakeBox([[running(1), running(2), done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1"])
        self.assertEqual(box.calls, ["fetch run-1"])
        self.assertIn("succeeded", self.alerts[-1])
        self.assertNotIn("PROVISIONAL", self.alerts[-1])

    def test_stalled_log_is_stopped_and_relaunched(self) -> None:
        stall = [running(5)] * 11  # 10 unchanged polls x 5 min = 50 min > 45
        box = FakeBox([stall + [done({"exit_code": 1})], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertIn("stop run-1", box.calls)
        self.assertEqual([run for run, _ in box.launched], ["run-1", "run-1-retry1"])

    def test_setup_idle_under_the_stall_limit_is_left_alone(self) -> None:
        box = FakeBox([[running(5)] * 8 + [done(OK)]])  # 35 min unchanged
        self.assertEqual(self.make(box).loop(), "success")
        self.assertNotIn("stop run-1", box.calls)

    def test_long_cell_that_keeps_using_cpu_is_not_stopped(self) -> None:
        busy = [running(5, cpu=600.0 * i) for i in range(20)]  # log flat for 100 min, CPU climbing
        box = FakeBox([busy + [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertNotIn("stop run-1", box.calls)
        self.assertEqual(len(box.launched), 1)

    def test_stall_stop_that_never_writes_timing_still_ends_the_attempt(self) -> None:
        stall = [running(5)] * 11
        box = FakeBox([stall + [watch.Probe(None, 5, "", False)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1", "run-1-retry1"])
        self.assertIn("`run-1` ended: infra, exit None", self.log())

    def test_unreachable_while_running_halts_without_a_second_run(self) -> None:
        box = FakeBox([[running(1)] + [None] * 6])
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertNotIn("restage", box.calls)
        self.assertEqual(len(box.launched), 1)

    def test_non_oom_relaunch_keeps_workers(self) -> None:
        box = FakeBox([[done({"exit_code": 137}, "Killed")], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(box.launched[1][1]["ABACUS_6A_WORKERS"], "4")

    def test_spend_is_rechecked_after_the_autofix_session(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [done(OK)]])
        watcher = self.make(box, extra_usd=0.0)
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if self.fixes else 10.0  # the 3 h fix session billed $5
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)
        self.assertIn("instance.json", self.alerts[-1])  # says the config now points at the fix
        self.assertNotIn("restage", box.calls)  # no restage either: it bills for up to 2 h

    def test_spend_is_rechecked_after_restaging_the_fix(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [done(OK)]])
        watcher = self.make(box, extra_usd=0.0)
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if "restage" in box.calls else 10.0
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)

    def test_success_alert_says_when_outputs_were_not_copied_back(self) -> None:
        box = FakeBox([[done(OK)]])
        box.fetch_ok = False
        self.assertEqual(self.make(box).loop(), "success")
        self.assertIn("NOT copied back", self.alerts[-1])

    def test_a_crash_is_reported_not_silent(self) -> None:
        box = FakeBox([[done(OK)]])

        def status():
            raise RuntimeError("boom")

        box.status = status
        self.assertEqual(self.make(box).watch(), "halt")
        self.assertIn("crashed", self.alerts[-1])
        self.assertIn("box left up", self.alerts[-1])

    def test_oom_relaunch_halves_workers(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, OOM)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(box.launched[1][1]["ABACUS_6A_WORKERS"], "2")

    def test_infra_retries_are_capped(self) -> None:
        killed = [done({"exit_code": 137}, "Killed")]
        box = FakeBox([killed, killed, killed, [done(OK)]])
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual(len(box.launched), 3)
        self.assertIn("halted", self.alerts[-1])

    def test_dead_launcher_without_timing_is_infra(self) -> None:
        box = FakeBox([[running(1), watch.Probe(None, 1, "", False)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(len(box.launched), 2)

    def test_code_failure_runs_one_autofix_and_marks_it_provisional(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(len(self.fixes), 1)
        run, attempt, _sha, outputs, tail, model = self.fixes[0]
        self.assertEqual((run, attempt, model), ("run-1", 1, "sonnet"))
        self.assertEqual(outputs, self.tmp / "run-1")
        self.assertIn("ContractViolation", tail)
        self.assertEqual(self.shas, ["f" * 40])
        self.assertEqual(box.calls, ["fetch run-1", "restage", "fetch run-1-autofix1"])
        self.assertEqual(box.launched[1][0], "run-1-autofix1")
        self.assertIn("PROVISIONAL", self.alerts[-1])

    def test_second_code_failure_halts(self) -> None:
        failed = [done({"exit_code": 1}, TRACEBACK)]
        box = FakeBox([failed, failed])
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual(len(self.fixes), 1)

    def test_autofix_without_a_pushed_commit_halts_before_restaging(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)]])
        self.assertEqual(self.make(box, fix_result=None).loop(), "halt")
        self.assertEqual(self.shas, [])
        self.assertNotIn("restage", box.calls)

    def test_stopped_box_is_restaged_then_relaunched(self) -> None:
        box = FakeBox([[running(1), None], [done(OK)]])
        original = box.probe

        def probe(run):
            step = original(run)
            if step is None:
                box.actual = "stopped"
            return step

        box.probe = probe
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(box.calls[0], "restage")
        self.assertEqual(box.launched[1][0], "run-1-retry1")

    def test_unknown_spend_never_launches(self) -> None:
        box = FakeBox([[done(OK)]], spend=None)
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual(box.launched, [])

    def test_spend_past_the_ceiling_halts_instead_of_relaunching(self) -> None:
        box = FakeBox([[done({"exit_code": 137}, "Killed")], [done(OK)]])
        watcher = self.make(box, extra_usd=0.0)  # ceiling = start spend + one attempt
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if box.launched else 10.0
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)


if __name__ == "__main__":
    unittest.main()
