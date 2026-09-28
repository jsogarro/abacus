"""Run explicit unittest directories with a nonempty, no-skip policy.

Every directory runs in a fresh interpreter, so a test that terminates its own
process cannot make this runner exit zero with no summary. ``--in-process``
runs one directory here instead, which is what
``coverage run .../run_required_suite.py --in-process SUITE`` needs to measure a
suite directly; parent coverage does not measure child interpreters without
separate configuration. Expected failures also fail required checks, and a
coroutine test method on a plain ``TestCase`` fails the gate because unittest
never awaits it. Generator and async-generator test methods also fail the gate
because unittest never iterates them. This is not a network guard.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, replace
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import TextIO
import unittest


@dataclass(frozen=True)
class Counts:
    """Unittest counts, including synthetic discovery and fixture outcomes.

    Errors/skips can describe fixtures and failures can describe subtests, so
    outcome counts need not sum to tests_run. Successes are counted explicitly.
    """

    discovered: int = 0
    tests_run: int = 0
    successes: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    expected_failures: int = 0
    unexpected_successes: int = 0
    discovery_errors: int = 0
    runner_errors: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "discovered": self.discovered,
            "tests_run": self.tests_run,
            "successes": self.successes,
            "failures": self.failures,
            "errors": self.errors,
            "skipped": self.skipped,
            "expected_failures": self.expected_failures,
            "unexpected_successes": self.unexpected_successes,
            "discovery_errors": self.discovery_errors,
            "runner_errors": self.runner_errors,
        }


@dataclass(frozen=True)
class SuiteReport:
    directory: str
    counts: Counts = field(default_factory=Counts)
    problems: tuple[str, ...] = ()
    child_exit_code: int | None = None
    counts_available: bool = True

    @property
    def passed(self) -> bool:
        counts = self.counts
        return (
            self.counts_available and not self.problems
            and counts.discovered > 0
            and counts.discovered == counts.tests_run == counts.successes
            and not any((counts.failures, counts.errors, counts.skipped,
                         counts.expected_failures, counts.unexpected_successes,
                         counts.discovery_errors, counts.runner_errors))
            and self.child_exit_code in (None, 0)
        )

    def to_dict(self) -> dict[str, object]:
        return {"directory": self.directory, "counts": self.counts.to_dict(),
                "problems": list(self.problems), "passed": self.passed,
                "child_exit_code": self.child_exit_code,
                "counts_available": self.counts_available}


class _Result(unittest.TestResult):
    def __init__(self) -> None:
        super().__init__()
        self.successes = 0

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.successes += 1


def _check_import_roots(directory: Path) -> None:
    """Reject occupied suite/helper names without evicting loaded modules."""
    roots = {
        path.stem if path.is_file() else path.name
        for path in directory.iterdir()
        if (path.suffix == ".py" and path.stem != "__init__"
            or path.is_dir() and (path / "__init__.py").is_file())
    }
    occupied = sorted(name for name in sys.modules.copy() if name.partition(".")[0] in roots)
    if occupied:
        raise ImportError("Suite import roots already loaded: " + ", ".join(occupied))


def _unexecuted_tests(suite: unittest.TestSuite) -> list[tuple[str, str]]:
    """Report methods whose bodies unittest never awaits or iterates."""
    unexecuted: list[tuple[str, str]] = []
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            unexecuted.extend(_unexecuted_tests(test))
            continue
        method = getattr(test, getattr(test, "_testMethodName", ""), None)
        if inspect.isgeneratorfunction(method) or inspect.isasyncgenfunction(method):
            unexecuted.append((test.id(), "uniterated_generator"))
        elif (inspect.iscoroutinefunction(method)
              and not isinstance(test, unittest.IsolatedAsyncioTestCase)):
            unexecuted.append((test.id(), "unawaited_coroutine"))
    return unexecuted


def _run_direct(directory: Path, pattern: str, stream: TextIO) -> SuiteReport:
    if not directory.is_dir():
        return SuiteReport(str(directory), problems=("missing_directory",))

    loader = unittest.TestLoader()
    result = _Result()
    discovered = discovery_errors = runner_errors = 0
    problems: list[str] = []
    environment, import_path, cwd = os.environ.copy(), sys.path[:], Path.cwd()
    try:
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                _check_import_roots(directory)
                sys.path.insert(0, str(directory))
                suite = loader.discover(str(directory), pattern=pattern,
                                        top_level_dir=str(directory))
                discovered = suite.countTestCases()
                for identifier, problem in _unexecuted_tests(suite):
                    stream.write(f"{problem.upper().replace('_', ' ')} {identifier}\n")
                    problems.append(problem)
            except (Exception, SystemExit):
                discovery_errors += 1
                problems.append("discovery_exception")
                traceback.print_exc(file=stream)
            else:
                result.startTestRun()
                try:
                    suite.run(result)
                except (Exception, SystemExit):
                    runner_errors += 1
                    problems.append("runner_exception")
                    traceback.print_exc(file=stream)
                finally:
                    result.stopTestRun()
            for discovery_error in loader.errors:
                stream.write(f"{discovery_error}\n")
            for test, diagnostic in result.failures + result.errors + result.expectedFailures:
                stream.write(f"{test.id()}\n{diagnostic}\n")
            for test, reason in result.skipped:
                stream.write(f"SKIP {test.id()}: {reason}\n")
            for test in result.unexpectedSuccesses:
                stream.write(f"UNEXPECTED SUCCESS {test.id()}\n")
    finally:
        os.environ.clear()
        os.environ.update(environment)
        sys.path[:] = import_path
        os.chdir(cwd)

    if discovered == 0:
        problems.append("zero_discovered")
    if result.testsRun == 0:
        problems.append("zero_run")
    if result.testsRun != discovered or result.shouldStop:
        problems.append("incomplete_run")
    return SuiteReport(str(directory), Counts(
        discovered=discovered, tests_run=result.testsRun, successes=result.successes,
        failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        expected_failures=len(result.expectedFailures),
        unexpected_successes=len(result.unexpectedSuccesses),
        discovery_errors=discovery_errors + len(loader.errors), runner_errors=runner_errors,
    ), tuple(problems))


def _child_report(output: str, directory: Path) -> SuiteReport:
    """Validate our JSON protocol; never infer unittest results from log text."""
    payload: object = json.loads(output)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON summary object")
    suites: object = payload.get("suites")
    if not isinstance(suites, list) or len(suites) != 1:
        raise ValueError("Expected exactly one child suite")
    data: object = suites[0]
    if not isinstance(data, dict) or data.get("directory") != str(directory):
        raise ValueError("Child suite directory mismatch")
    raw_counts: object = data.get("counts")
    if not isinstance(raw_counts, dict) or raw_counts.keys() != Counts().to_dict().keys():
        raise ValueError("Invalid child count fields")
    counts: dict[str, int] = {}
    for name in Counts().to_dict():
        value: object = raw_counts[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("Invalid child count: " + name)
        counts[name] = value
    raw_problems: object = data.get("problems")
    if not isinstance(raw_problems, list):
        raise ValueError("Invalid child problems")
    problems: list[str] = []
    for problem in raw_problems:
        if not isinstance(problem, str):
            raise ValueError("Invalid child problem")
        problems.append(problem)
    report = SuiteReport(str(directory), Counts(**counts), tuple(problems))
    if data.get("counts_available") is not True or data.get("passed") is not report.passed:
        raise ValueError("Child status disagrees with counts")
    return report


def _run_child(directory: Path, pattern: str, stream: TextIO) -> SuiteReport:
    try:
        child = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()),
             "--pattern", pattern, "--in-process", "--", str(directory)],
            capture_output=True, text=True, errors="replace", check=False,
        )
    except (OSError, ValueError) as error:
        stream.write(f"{directory}: {error}\n")
        return SuiteReport(str(directory), Counts(runner_errors=1), ("child_launch_error",))
    stream.write(child.stderr)
    try:
        report = _child_report(child.stdout, directory)
    except (ValueError, TypeError) as error:
        stream.write(f"{directory}: {error}\n")
        return SuiteReport(str(directory), Counts(runner_errors=1),
                           ("child_summary_error",), child.returncode, counts_available=False)
    expected_exit = 0 if report.passed else 1
    if child.returncode != expected_exit:
        report = replace(report, counts=replace(
            report.counts, runner_errors=report.counts.runner_errors + 1),
            problems=report.problems + ("child_exit_mismatch",))
    return replace(report, child_exit_code=child.returncode)


def run_suites(
    directories: Sequence[str | Path], *, pattern: str = "test*.py",
    stream: TextIO | None = None, in_process: bool = False,
) -> tuple[SuiteReport, ...]:
    """Run every explicit directory, in order, regardless of previous failures.

    Suites run in fresh processes with the caller's environment/cwd, so a test
    that calls ``os._exit`` is reported rather than mistaken for success.
    ``in_process=True`` runs exactly one directory here instead, restoring
    environment/path/cwd but retaining imports; occupied suite names then fail
    conservatively on subsequent API calls. This API is synchronous and is not
    intended for concurrent in-process use.
    """
    paths = tuple(Path(directory).absolute() for directory in directories)
    if in_process and len(paths) != 1:
        raise ValueError("in_process runs exactly one directory")
    diagnostics = sys.stderr if stream is None else stream
    run = _run_direct if in_process else _run_child
    return tuple(run(path, pattern, diagnostics) for path in paths)


def summarize(reports: Sequence[SuiteReport]) -> dict[str, object]:
    totals = Counts().to_dict()
    for report in reports:
        for name, count in report.counts.to_dict().items():
            totals[name] += count
    passed = bool(reports) and all(report.passed for report in reports)
    return {"passed": passed, "exit_code": 0 if passed else 1,
            "counts_complete": all(report.counts_available for report in reports),
            "totals": totals, "suites": [report.to_dict() for report in reports]}


class _Arguments(argparse.Namespace):
    directories: list[Path]
    pattern: str
    in_process: bool


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="Explicit suite directories")
    parser.add_argument("--pattern", default="test*.py", help="Unittest discovery pattern")
    parser.add_argument("--in-process", action="store_true",
                        help="Run one directory in this interpreter, for coverage measurement")
    args = parser.parse_args(argv, namespace=_Arguments())
    if args.in_process and len(args.directories) != 1:
        parser.error("--in-process runs exactly one directory")
    reports = run_suites(args.directories, pattern=args.pattern, in_process=args.in_process)
    print(json.dumps(summarize(reports), sort_keys=True, separators=(",", ":")))
    return 0 if reports and all(report.passed for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
