"""Independent, temporary unittest suites exercising the required-suite gate."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT / "scripts" / "run_required_suite.py"
sys.path.insert(0, str(PROJECT))
from scripts import run_required_suite as runner


PASSING = """
    import unittest
    class Passing(unittest.TestCase):
        def test_pass(self):
            self.assertEqual(6 * 7, 42)
"""


def mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise AssertionError(f"Expected an object, got {value!r}")
    return {key: item for key, item in value.items()}


class RequiredSuiteTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="abacus-required-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def suite(self, name: str, source: str = PASSING, *, filename: str = "test_case.py") -> Path:
        directory = self.root / name
        directory.mkdir()
        (directory / filename).write_text(textwrap.dedent(source), encoding="utf-8")
        return directory

    def cli(
        self, *directories: Path, pattern: str | None = None, in_process: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        arguments = ["--pattern", pattern] if pattern is not None else []
        if in_process:
            arguments.append("--in-process")
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(SCRIPT), *arguments,
             *(str(directory) for directory in directories)],
            cwd=self.root, env={"PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, timeout=30, check=False,
        )

    def summary(
        self, process: subprocess.CompletedProcess[str], exit_code: int,
    ) -> dict[str, object]:
        self.assertEqual(process.returncode, exit_code, process.stderr + process.stdout)
        self.assertEqual(process.stdout.count("\n"), 1, process.stdout)
        value: object = json.loads(process.stdout)
        summary = mapping(value)
        self.assertIs(summary["passed"], exit_code == 0)
        self.assertEqual(summary["exit_code"], exit_code)
        return summary

    def reports(self, summary: dict[str, object]) -> list[dict[str, object]]:
        suites = summary["suites"]
        if not isinstance(suites, list):
            self.fail("Expected suite reports")
        return [mapping(suite) for suite in suites]

    def assert_counts(self, counts: object, **expected: int) -> None:
        complete = dict(discovered=0, tests_run=0, successes=0, failures=0,
                        errors=0, skipped=0, expected_failures=0,
                        unexpected_successes=0, discovery_errors=0, runner_errors=0)
        complete.update(expected)
        self.assertEqual(mapping(counts), complete)

    def single(self, directory: Path, exit_code: int = 1) -> dict[str, object]:
        summary = self.summary(self.cli(directory), exit_code)
        reports = self.reports(summary)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["directory"], str(directory))
        self.assertEqual(reports[0]["child_exit_code"], exit_code)
        self.assertEqual(reports[0]["counts"], summary["totals"])
        return reports[0]

    def in_process(self, directory: Path, exit_code: int = 1) -> dict[str, object]:
        summary = self.summary(self.cli(directory, in_process=True), exit_code)
        reports = self.reports(summary)
        self.assertEqual(len(reports), 1)
        self.assertIsNone(reports[0]["child_exit_code"])
        return reports[0]

    def test_passing_suite_counts_and_json_stdout(self) -> None:
        directory = self.suite("passing", """
            import sys
            import unittest
            print("import output")
            class Passing(unittest.TestCase):
                def test_one(self):
                    print("test output")
                    self.assertEqual(3 + 4, 7)
                def test_two(self):
                    print("stderr output", file=sys.stderr)
                    self.assertTrue(True)
        """)
        process = self.cli(directory)
        summary = self.summary(process, 0)
        self.assert_counts(summary["totals"], discovered=2, tests_run=2, successes=2)
        self.assertIn("import output", process.stderr)
        self.assertIn("test output", process.stderr)
        self.assertIn("stderr output", process.stderr)

    def test_empty_directory_fails(self) -> None:
        directory = self.root / "empty"
        directory.mkdir()
        report = self.single(directory)
        self.assert_counts(report["counts"])
        self.assertEqual(report["problems"], ["zero_discovered", "zero_run"])

    def test_missing_directory_fails(self) -> None:
        report = self.single(self.root / "missing")
        self.assert_counts(report["counts"])
        self.assertEqual(report["problems"], ["missing_directory"])

    def test_file_is_not_a_suite_directory(self) -> None:
        directory = self.suite("a_file")
        report = self.single(directory / "test_case.py")
        self.assert_counts(report["counts"])
        self.assertEqual(report["problems"], ["missing_directory"])

    def test_pattern_selects_real_tests_and_empty_selection_fails(self) -> None:
        directory = self.suite("pattern", filename="check_required.py")
        self.assert_counts(self.single(directory)["counts"])
        summary = self.summary(self.cli(directory, pattern="check_*.py"), 0)
        self.assert_counts(summary["totals"], discovered=1, tests_run=1, successes=1)

    def test_skipped_method_fails_alongside_a_passing_test(self) -> None:
        directory = self.suite("method_skip", """
            import unittest
            class Cases(unittest.TestCase):
                @unittest.skip("required dependency absent")
                def test_skip(self):
                    self.fail("unreachable")
                def test_pass(self):
                    self.assertEqual(2 + 2, 4)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=2,
                           tests_run=2, successes=1, skipped=1)

    def test_import_skip_fails(self) -> None:
        directory = self.suite("import_skip", """
            import unittest
            raise unittest.SkipTest("module unavailable")
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1, skipped=1)

    def test_class_fixture_skip_retains_discovered_and_zero_run_counts(self) -> None:
        directory = self.suite("fixture_skip", """
            import unittest
            class Cases(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise unittest.SkipTest("class unavailable")
                def test_one(self):
                    self.fail("unreachable")
                def test_two(self):
                    self.fail("unreachable")
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=2, skipped=1)

    def test_skipped_subtest_fails(self) -> None:
        directory = self.suite("subtest_skip", """
            import unittest
            class Cases(unittest.TestCase):
                def test_subtests(self):
                    with self.subTest(value=1):
                        self.skipTest("missing required case")
                    with self.subTest(value=2):
                        self.assertEqual(2, 2)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1, skipped=1)

    def test_import_error_does_not_hide_other_discovered_tests(self) -> None:
        directory = self.suite("import_error", "raise ImportError('independent fixture')")
        (directory / "test_passing.py").write_text(textwrap.dedent(PASSING), encoding="utf-8")
        self.assert_counts(self.single(directory)["counts"], discovered=2, tests_run=2,
                           successes=1, errors=1, discovery_errors=1)

    def test_syntax_error_is_a_discovery_error(self) -> None:
        directory = self.suite("syntax_error", "def invalid(:\n")
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           errors=1, discovery_errors=1)

    def test_import_system_exit_zero_is_an_error(self) -> None:
        directory = self.suite("import_exit", "raise SystemExit(0)\n")
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           errors=1, discovery_errors=1)

    def test_load_tests_error_fails(self) -> None:
        directory = self.suite("load_error", """
            def load_tests(loader, tests, pattern):
                raise RuntimeError("load hook failed")
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           errors=1, discovery_errors=1)

    def test_loader_errors_cannot_be_discarded_by_load_tests(self) -> None:
        directory = self.suite("discarded_error", PASSING + """
    def load_tests(loader, tests, pattern):
        loader.loadTestsFromName("required_suite_intentionally_absent_module")
        return tests
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           successes=1, discovery_errors=1)

    def test_failure_and_error_both_count_and_do_not_stop_later_tests(self) -> None:
        directory = self.suite("outcomes", """
            import unittest
            class Cases(unittest.TestCase):
                def test_a_failure(self):
                    self.assertEqual(1, 2)
                def test_b_error(self):
                    raise RuntimeError("fixture error")
                def test_c_success(self):
                    self.assertEqual(5, 5)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=3, tests_run=3,
                           successes=1, failures=1, errors=1)

    def test_expected_failure_is_not_a_mandatory_pass(self) -> None:
        directory = self.suite("expected_failure", """
            import unittest
            class Cases(unittest.TestCase):
                @unittest.expectedFailure
                def test_expected(self):
                    self.assertEqual(1, 2)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           expected_failures=1)

    def test_unexpected_success_fails(self) -> None:
        directory = self.suite("unexpected_success", """
            import unittest
            class Cases(unittest.TestCase):
                @unittest.expectedFailure
                def test_unexpected(self):
                    self.assertEqual(1, 1)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           unexpected_successes=1)

    def test_subtest_counts_do_not_invent_negative_successes(self) -> None:
        directory = self.suite("subtests", """
            import unittest
            class Cases(unittest.TestCase):
                def test_subtests(self):
                    for value in (1, 2):
                        with self.subTest(value=value):
                            self.assertEqual(value, 0)
                    with self.subTest(value=3):
                        raise RuntimeError("subtest error")
                def test_pass(self):
                    self.assertEqual(8, 8)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=2, tests_run=2,
                           successes=1, failures=2, errors=1)

    def test_fixture_error_has_zero_run_tests(self) -> None:
        directory = self.suite("fixture_error", """
            import unittest
            class Cases(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise RuntimeError("fixture error")
                def test_one(self):
                    self.fail("unreachable")
                def test_two(self):
                    self.fail("unreachable")
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=2, errors=1)

    def test_discovered_suite_that_runs_nothing_fails(self) -> None:
        directory = self.suite("zero_run", PASSING + """
    class NoRun(unittest.TestSuite):
        def run(self, result, debug=False):
            return result
    def load_tests(loader, tests, pattern):
        return NoRun(tests)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1)

    def test_runner_system_exit_retains_partial_counts(self) -> None:
        directory = self.suite("runner_exit", PASSING + """
    class Interrupted(unittest.TestSuite):
        def run(self, result, debug=False):
            super().run(result)
            raise SystemExit(0)
    def load_tests(loader, tests, pattern):
        return Interrupted(tests)
        """)
        self.assert_counts(self.single(directory)["counts"], discovered=1, tests_run=1,
                           successes=1, runner_errors=1)

    def test_stopped_suite_fails_with_incomplete_counts(self) -> None:
        directory = self.suite("stopped", """
            import unittest
            class Cases(unittest.TestCase):
                def test_a_stop(self):
                    self._outcome.result.stop()
                def test_b_unreached(self):
                    self.fail("should not run")
        """)
        report = self.single(directory)
        self.assert_counts(report["counts"], discovered=2, tests_run=1, successes=1)
        self.assertEqual(report["problems"], ["incomplete_run"])

    def test_nested_package_relative_imports_are_discovered(self) -> None:
        directory = self.root / "nested"
        package = directory / "local_cases"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
        (package / "test_relative.py").write_text(textwrap.dedent("""
            import unittest
            from .helper import VALUE
            class Cases(unittest.TestCase):
                def test_value(self):
                    self.assertEqual(VALUE, 42)
        """), encoding="utf-8")
        self.assert_counts(self.single(directory, 0)["counts"], discovered=1,
                           tests_run=1, successes=1)

    def test_multisuite_continues_after_missing_empty_and_failed_suites(self) -> None:
        missing = self.root / "missing"
        empty = self.root / "empty"
        empty.mkdir()
        failed = self.suite("failed", PASSING.replace("6 * 7, 42", "6 * 7, 0"))
        passed = self.suite("passed")
        summary = self.summary(self.cli(missing, empty, failed, passed), 1)
        reports = self.reports(summary)
        self.assertEqual([report["directory"] for report in reports],
                         list(map(str, (missing, empty, failed, passed))))
        self.assertEqual([report["passed"] for report in reports], [False, False, False, True])
        self.assertEqual([report["child_exit_code"] for report in reports], [1, 1, 1, 0])
        self.assert_counts(reports[0]["counts"])
        self.assert_counts(reports[1]["counts"])
        self.assert_counts(reports[2]["counts"], discovered=1, tests_run=1, failures=1)
        self.assert_counts(reports[3]["counts"], discovered=1, tests_run=1, successes=1)
        self.assert_counts(summary["totals"], discovered=2, tests_run=2, successes=1, failures=1)

    def test_multisuite_imports_environment_and_loaded_core_do_not_leak(self) -> None:
        mutator = self.suite("mutator", """
            import os
            from pathlib import Path
            import sys
            from types import ModuleType
            import unittest
            import helper
            os.environ["ABACUS_S5_SUITE_CANARY"] = "modified"
            sys.modules["abacus_core"] = ModuleType("abacus_core")
            class Cases(unittest.TestCase):
                def test_mutate(self):
                    self.assertEqual(helper.VALUE, "first")
                    os.chdir(Path(__file__).parent)
                    sys.path.insert(0, "S5_PATH_CANARY")
                    self.fail("still run the next independent suite")
        """)
        observer = self.suite("observer", f"""
            import os
            from pathlib import Path
            import sys
            import unittest
            import helper
            class Cases(unittest.TestCase):
                def test_fresh(self):
                    self.assertEqual(helper.VALUE, "second")
                    self.assertNotIn("ABACUS_S5_SUITE_CANARY", os.environ)
                    self.assertNotIn("abacus_core", sys.modules)
                    self.assertNotIn("S5_PATH_CANARY", sys.path)
                    self.assertEqual(Path.cwd(), Path({str(self.root)!r}))
        """)
        (mutator / "helper.py").write_text("VALUE = 'first'\n", encoding="utf-8")
        (observer / "helper.py").write_text("VALUE = 'second'\n", encoding="utf-8")
        summary = self.summary(self.cli(mutator, observer), 1)
        self.assertEqual([report["passed"] for report in self.reports(summary)], [False, True])
        self.assert_counts(summary["totals"], discovered=2, tests_run=2, successes=1, failures=1)

    def test_multisuite_all_pass_and_repeated_directory_executes_again(self) -> None:
        first = self.suite("first")
        second = self.suite("second")
        summary = self.summary(self.cli(first, second, first), 0)
        self.assertEqual(len(self.reports(summary)), 3)
        self.assert_counts(summary["totals"], discovered=3, tests_run=3, successes=3)

    def test_multisuite_retains_skips_errors_and_expected_outcomes(self) -> None:
        skipped = self.suite("skipped", PASSING.replace(
            "def test_pass(self):", '@unittest.skip("required")\n        def test_pass(self):'))
        error = self.suite("error", "raise ImportError('missing fixture')\n")
        expected = self.suite("expected", PASSING.replace(
            "def test_pass(self):", "@unittest.expectedFailure\n        def test_pass(self):"
        ).replace("6 * 7, 42", "6 * 7, 0"))
        unexpected = self.suite("unexpected", PASSING.replace(
            "def test_pass(self):", "@unittest.expectedFailure\n        def test_pass(self):"))
        passing = self.suite("passing")
        summary = self.summary(self.cli(skipped, error, expected, unexpected, passing), 1)
        reports = self.reports(summary)
        self.assertEqual([report["child_exit_code"] for report in reports], [1, 1, 1, 1, 0])
        self.assert_counts(reports[0]["counts"], discovered=1, tests_run=1, skipped=1)
        self.assert_counts(reports[1]["counts"], discovered=1, tests_run=1,
                           errors=1, discovery_errors=1)
        self.assert_counts(reports[2]["counts"], discovered=1, tests_run=1, expected_failures=1)
        self.assert_counts(reports[3]["counts"], discovered=1, tests_run=1, unexpected_successes=1)
        self.assert_counts(reports[4]["counts"], discovered=1, tests_run=1, successes=1)
        self.assert_counts(summary["totals"], discovered=5, tests_run=5, successes=1,
                           errors=1, discovery_errors=1, skipped=1,
                           expected_failures=1, unexpected_successes=1)

    def test_symlink_loop_does_not_prevent_later_suite_execution(self) -> None:
        loop = self.root / "loop"
        loop.symlink_to(loop.name)
        passing = self.suite("passing")
        summary = self.summary(self.cli(loop, passing), 1)
        first, second = self.reports(summary)
        self.assertEqual(first["problems"], ["missing_directory"])
        self.assertIs(second["passed"], True)
        self.assert_counts(summary["totals"], discovered=1, tests_run=1, successes=1)

    def test_child_exit_without_summary_cannot_pass_and_later_suite_runs(self) -> None:
        early_exit = self.suite("early_exit", "import os\nos._exit(0)\n")
        passing = self.suite("passing")
        summary = self.summary(self.cli(early_exit, passing), 1)
        first, second = self.reports(summary)
        self.assert_counts(first["counts"], runner_errors=1)
        self.assertEqual(first["problems"], ["child_summary_error"])
        self.assertEqual(first["child_exit_code"], 0)
        self.assertIs(first["counts_available"], False)
        self.assertIs(summary["counts_complete"], False)
        self.assertIs(second["passed"], True)
        self.assert_counts(summary["totals"], discovered=1, tests_run=1,
                           successes=1, runner_errors=1)

    def test_child_actual_nonzero_exit_overrides_passing_counts(self) -> None:
        late_exit = self.suite("late_exit", PASSING + """
    import atexit
    import os
    import sys
    def fail_after_summary():
        sys.stdout.flush()
        os._exit(7)
    atexit.register(fail_after_summary)
        """)
        passing = self.suite("passing")
        summary = self.summary(self.cli(late_exit, passing), 1)
        first, second = self.reports(summary)
        self.assert_counts(first["counts"], discovered=1, tests_run=1,
                           successes=1, runner_errors=1)
        self.assertEqual(first["problems"], ["child_exit_mismatch"])
        self.assertEqual(first["child_exit_code"], 7)
        self.assertIs(second["passed"], True)

    def test_api_restores_environment_cwd_and_path_after_failure(self) -> None:
        directory = self.suite("api", """
            import os
            from pathlib import Path
            import sys
            import unittest
            os.environ["ABACUS_S5_API_NEW"] = "added"
            os.environ["ABACUS_S5_API_KEEP"] = "changed"
            del os.environ["ABACUS_S5_API_DELETE"]
            os.chdir(Path(__file__).parent)
            sys.path.insert(0, "API_PATH_CANARY")
            class Cases(unittest.TestCase):
                def test_failure(self):
                    self.fail("intentional")
        """, filename="test_required_api_restore_fixture.py")
        with patch.dict(os.environ, {"ABACUS_S5_API_KEEP": "original",
                                     "ABACUS_S5_API_DELETE": "preserved"}):
            original_environment = os.environ.copy()
            original_path, original_cwd = sys.path[:], Path.cwd()
            reports = runner.run_suites([directory], stream=io.StringIO(), in_process=True)
            self.assertEqual(os.environ, original_environment)
            self.assertEqual(sys.path, original_path)
            self.assertEqual(Path.cwd(), original_cwd)
        self.assertEqual(len(reports), 1)
        self.assertFalse(reports[0].passed)
        self.assert_counts(reports[0].counts.to_dict(), discovered=1, tests_run=1, failures=1)

    def test_api_rejects_preloaded_collision_without_evicting_modules(self) -> None:
        directory = self.suite("collision", filename="test_required_collision_fixture.py")
        existing_test = ModuleType("test_required_collision_fixture")
        existing_test.__file__ = str(self.root / "elsewhere" / "test_required_collision_fixture.py")
        existing_core = ModuleType("required_preloaded_core_canary")
        with patch.dict(sys.modules, {existing_test.__name__: existing_test,
                                      existing_core.__name__: existing_core}):
            report, = runner.run_suites([directory], stream=io.StringIO(), in_process=True)
            self.assertIs(sys.modules[existing_test.__name__], existing_test)
            self.assertIs(sys.modules[existing_core.__name__], existing_core)
        self.assertFalse(report.passed)
        self.assert_counts(report.counts.to_dict(), discovery_errors=1)

    def test_empty_api_request_fails_with_complete_zero_counts(self) -> None:
        reports = runner.run_suites([], stream=io.StringIO())
        self.assertEqual(reports, ())
        summary = runner.summarize(reports)
        self.assertIs(summary["passed"], False)
        self.assertEqual(summary["exit_code"], 1)
        self.assert_counts(summary["totals"])

    def test_coroutine_test_method_is_not_a_pass(self) -> None:
        directory = self.suite("coroutine", """
            import unittest
            class Cases(unittest.TestCase):
                async def test_never_awaited(self):
                    self.fail("unittest calls this without awaiting it")
        """)
        report = self.single(directory)
        self.assertIn("unawaited_coroutine", report["problems"])
        self.assertIs(report["passed"], False)

    def test_isolated_asyncio_coroutine_is_a_pass(self) -> None:
        directory = self.suite("asyncio", """
            import unittest
            class Cases(unittest.IsolatedAsyncioTestCase):
                async def test_awaited(self):
                    self.assertEqual(6 * 7, 42)
        """)
        report = self.single(directory, exit_code=0)
        self.assertEqual(report["problems"], [])
        self.assert_counts(report["counts"], discovered=1, tests_run=1, successes=1)

    def test_generator_methods_cannot_pass_with_failure_and_pass_controls(self) -> None:
        for base in ("TestCase", "IsolatedAsyncioTestCase"):
            for prefix in ("", "async "):
                with self.subTest(base=base, prefix=prefix):
                    directory = self.suite(f"generator-{base}-{bool(prefix)}", f"""
                        import unittest
                        class Cases(unittest.{base}):
                            {prefix}def test_never_iterated(self):
                                self.fail("generator body must not silently pass")
                                yield 1
                    """)
                    for in_process in (False, True):
                        summary = self.summary(self.cli(directory, in_process=in_process), 1)
                        report, = self.reports(summary)
                        self.assertIn("uniterated_generator", report["problems"])
                        self.assertIs(report["passed"], False)
        failed = self.suite("ordinary-failure", PASSING.replace("6 * 7, 42", "6 * 7, 0"))
        passed = self.suite("ordinary-pass")
        summary = self.summary(self.cli(failed, passed), 1)
        failure, success = self.reports(summary)
        self.assert_counts(failure["counts"], discovered=1, tests_run=1, failures=1)
        self.assertIs(failure["passed"], False)
        self.assert_counts(success["counts"], discovered=1, tests_run=1, successes=1)
        self.assertIs(success["passed"], True)

    def test_suite_that_terminates_the_interpreter_cannot_pass(self) -> None:
        directory = self.suite("terminate", """
            import os
            import unittest
            class Cases(unittest.TestCase):
                def test_a_terminates(self):
                    os._exit(0)
                def test_b_unreached(self):
                    self.fail("must never be reported as a pass")
        """)
        summary = self.summary(self.cli(directory), 1)
        report = self.reports(summary)[0]
        self.assertEqual(report["child_exit_code"], 0)
        self.assertIs(report["counts_available"], False)
        self.assertIn("child_summary_error", report["problems"])

    def test_in_process_flag_runs_here_and_rejects_several_directories(self) -> None:
        directory = self.suite("inprocess")
        self.assertEqual(self.in_process(directory, exit_code=0)["directory"], str(directory))
        process = self.cli(directory, self.suite("second"), in_process=True)
        self.assertEqual(process.returncode, 2)
        self.assertIn("--in-process", process.stderr)
        with self.assertRaises(ValueError):
            runner.run_suites([directory, directory], stream=io.StringIO(), in_process=True)

    def test_cli_requires_an_explicit_suite(self) -> None:
        process = self.cli()
        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")
        self.assertIn("directories", process.stderr)


if __name__ == "__main__":
    unittest.main()
