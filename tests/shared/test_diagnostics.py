"""Offline contract tests for the shared monthly diagnostics API."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib
import math
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from abacus_core import diagnostics


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_ID = "a" * 64
CONFIG_SHA256 = "b" * 64
TRANSFORM_SHA256 = "c" * 64


def monthly_frame(
    values: list[object],
    *,
    dates: list[object] | None = None,
    missing: list[bool] | None = None,
) -> pd.DataFrame:
    date_values = (
        list(pd.date_range("2020-01-31", periods=len(values), freq="ME"))
        if dates is None
        else dates
    )
    missing_values = (
        [
            value is None
            or value is pd.NA
            or value is pd.NaT
            or (isinstance(value, float) and math.isnan(value))
            for value in values
        ]
        if missing is None
        else missing
    )
    return pd.DataFrame(
        {"period_end": date_values, "value": values, "missing": missing_values}
    )


class DiagnosticReportTests(unittest.TestCase):
    def test_report_records_identity_range_counts_fraction_and_transformations(self) -> None:
        frame = monthly_frame(
            [3.0, 1.0, float("nan")],
            dates=[
                pd.Timestamp("2021-03-31"),
                pd.Timestamp("2021-01-31"),
                pd.Timestamp("2021-02-28"),
            ],
            missing=[False, False, True],
        )

        report = diagnostics.diagnose_monthly(
            frame,
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            metadata={
                "transformations": ("level", "mom_fraction", "yoy_fraction"),
            },
        )

        self.assertEqual(report.snapshot_id, SNAPSHOT_ID)
        self.assertEqual(report.config_sha256, CONFIG_SHA256)
        self.assertEqual(report.transform_sha256, TRANSFORM_SHA256)
        self.assertEqual(report.date_start, pd.Timestamp("2021-01-31"))
        self.assertEqual(report.date_end, pd.Timestamp("2021-03-31"))
        self.assertEqual(report.total_rows, 3)
        self.assertEqual(report.usable_rows, 2)
        self.assertEqual(report.missing_rows, 1)
        self.assertEqual(report.missing_fraction, 1.0 / 3.0)
        self.assertEqual(
            report.transformation_ids,
            ("level", "mom_fraction", "yoy_fraction"),
        )
        self.assertEqual(report.stationarity_status, "unavailable")
        self.assertEqual(report.failure, "stationarity checker unavailable")

        with self.assertRaises(FrozenInstanceError):
            report.snapshot_id = "d" * 64

    def test_checker_success_requires_declared_threshold_or_criterion(self) -> None:
        frame = monthly_frame([float(index) for index in range(12)])
        original = frame.copy(deep=True)
        received: list[pd.Series[float]] = []

        def checker(sample: pd.Series[float]) -> float:
            received.append(sample.copy(deep=True))
            sample.iloc[0] = -999.0
            return 0.01

        threshold_report = diagnostics.diagnose_monthly(
            frame,
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("yoy_fraction",),
            checker=checker,
            min_sample=12,
            pvalue_threshold=0.05,
        )

        self.assertEqual(threshold_report.stationarity_status, "passed")
        self.assertEqual(threshold_report.stationarity_pvalue, 0.01)
        self.assertIsNone(threshold_report.failure)
        self.assertEqual(received[0].tolist(), [float(index) for index in range(12)])
        assert_frame_equal(frame, original)

        criterion_report = diagnostics.diagnose_monthly(
            frame,
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("yoy_fraction",),
            checker=lambda sample: 0.25,
            min_sample=12,
            criterion=lambda pvalue: pvalue <= 0.25,
        )

        self.assertEqual(criterion_report.stationarity_status, "passed")
        self.assertEqual(criterion_report.stationarity_pvalue, 0.25)
        self.assertIsNone(criterion_report.failure)

    def test_valid_checker_result_without_criterion_does_not_fallback_to_passed(self) -> None:
        report = diagnostics.diagnose_monthly(
            monthly_frame([1.0]),
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("level",),
            checker=lambda sample: 0.001,
            min_sample=1,
        )

        self.assertEqual(report.stationarity_status, "failed")
        self.assertEqual(report.stationarity_pvalue, 0.001)
        self.assertEqual(report.failure, "stationarity criterion was not declared")

    def test_insufficient_sample_does_not_call_checker(self) -> None:
        def checker(sample: pd.Series[float]) -> float:
            raise AssertionError("checker must not run for an insufficient sample")

        report = diagnostics.diagnose_monthly(
            monthly_frame([1.0, None, 2.0], missing=[False, True, False]),
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("mom_fraction",),
            checker=checker,
            min_sample=3,
            pvalue_threshold=0.05,
        )

        self.assertEqual(report.stationarity_status, "insufficient_sample")
        self.assertEqual(report.usable_rows, 2)
        self.assertEqual(report.missing_rows, 1)
        self.assertIsNone(report.stationarity_pvalue)
        self.assertEqual(report.failure, "finite sample is below min_sample")

    def test_checker_exception_is_failed_with_fixed_redacted_failure(self) -> None:
        def checker(sample: pd.Series[float]) -> float:
            raise RuntimeError("provider secret and credential details")

        report = diagnostics.diagnose_monthly(
            monthly_frame([1.0]),
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("level",),
            checker=checker,
            min_sample=1,
            pvalue_threshold=0.05,
        )

        self.assertEqual(report.stationarity_status, "failed")
        self.assertIsNone(report.stationarity_pvalue)
        self.assertEqual(report.failure, "stationarity checker raised an exception")
        self.assertNotIn("provider", report.failure or "")
        self.assertNotIn("credential", report.failure or "")

    def test_invalid_checker_result_is_failed_without_recording_it(self) -> None:
        report = diagnostics.diagnose_monthly(
            monthly_frame([1.0]),
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("level",),
            checker=lambda sample: 1.1,
            min_sample=1,
            pvalue_threshold=0.05,
        )

        self.assertEqual(report.stationarity_status, "failed")
        self.assertIsNone(report.stationarity_pvalue)
        self.assertEqual(
            report.failure,
            "stationarity checker returned an invalid result",
        )

    def test_unavailable_checker_is_reported_without_fallback(self) -> None:
        report = diagnostics.diagnose_monthly(
            monthly_frame([1.0, 2.0]),
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("level",),
            min_sample=1,
        )

        self.assertEqual(report.stationarity_status, "unavailable")
        self.assertIsNone(report.stationarity_pvalue)
        self.assertEqual(report.failure, "stationarity checker unavailable")

    def test_rejects_duplicate_dates_non_month_end_and_invalid_values(self) -> None:
        duplicate_dates = monthly_frame(
            [1.0, 2.0],
            dates=[pd.Timestamp("2024-01-31"), pd.Timestamp("2024-01-31")],
            missing=[False, False],
        )
        with self.assertRaisesRegex(ValueError, "dates must be unique"):
            diagnostics.diagnose_monthly(
                duplicate_dates,
                SNAPSHOT_ID,
                CONFIG_SHA256,
                TRANSFORM_SHA256,
                transformation_ids=("level",),
            )

        for invalid_date in ("2024-02-28", "2024-01-31 12:00:00", "not-a-date"):
            with self.subTest(invalid_date=invalid_date):
                with self.assertRaises(ValueError):
                    diagnostics.diagnose_monthly(
                        monthly_frame([1.0], dates=[invalid_date], missing=[False]),
                        SNAPSHOT_ID,
                        CONFIG_SHA256,
                        TRANSFORM_SHA256,
                        transformation_ids=("level",),
                    )

        for invalid_value in (True, "1", float("inf"), [1.0]):
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaises(ValueError):
                    diagnostics.diagnose_monthly(
                        monthly_frame([invalid_value], missing=[False]),
                        SNAPSHOT_ID,
                        CONFIG_SHA256,
                        TRANSFORM_SHA256,
                        transformation_ids=("level",),
                    )

    def test_missing_flag_must_match_value_and_nan_is_missing(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing flags must agree"):
            diagnostics.diagnose_monthly(
                monthly_frame([None], missing=[False]),
                SNAPSHOT_ID,
                CONFIG_SHA256,
                TRANSFORM_SHA256,
                transformation_ids=("level",),
            )

        for missing_value in (None, float("nan"), pd.NA, pd.NaT):
            with self.subTest(missing_value=repr(missing_value)):
                report = diagnostics.diagnose_monthly(
                    monthly_frame([missing_value], missing=[True]),
                    SNAPSHOT_ID,
                    CONFIG_SHA256,
                    TRANSFORM_SHA256,
                    transformation_ids=("level",),
                )
                self.assertEqual(report.total_rows, 1)
                self.assertEqual(report.usable_rows, 0)
                self.assertEqual(report.missing_rows, 1)
                self.assertEqual(report.missing_fraction, 1.0)

    def test_input_and_prior_report_are_isolated_from_future_row(self) -> None:
        past = monthly_frame([float(index) for index in range(12)])
        original = past.copy(deep=True)

        def checker(sample: pd.Series[float]) -> float:
            return 0.01

        past_report = diagnostics.diagnose_monthly(
            past,
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("yoy_fraction",),
            checker=checker,
            min_sample=12,
            pvalue_threshold=0.05,
        )
        future = pd.concat(
            [
                past,
                monthly_frame(
                    [9999.0],
                    dates=[pd.Timestamp("2021-01-31")],
                    missing=[False],
                ),
            ],
            ignore_index=True,
        )
        future_report = diagnostics.diagnose_monthly(
            future,
            SNAPSHOT_ID,
            CONFIG_SHA256,
            TRANSFORM_SHA256,
            transformation_ids=("yoy_fraction",),
            checker=checker,
            min_sample=12,
            pvalue_threshold=0.05,
        )

        assert_frame_equal(past, original)
        self.assertEqual(past_report.total_rows, 12)
        self.assertEqual(past_report.date_end, pd.Timestamp("2020-12-31"))
        self.assertEqual(past_report.stationarity_pvalue, 0.01)
        self.assertEqual(future_report.total_rows, 13)
        self.assertEqual(future_report.date_end, pd.Timestamp("2021-01-31"))


class WrapperAndImportTests(unittest.TestCase):
    def test_notebook_wrapper_reexports_exact_shared_objects_and_names(self) -> None:
        sys.path.insert(0, str(ROOT / "notebook"))
        try:
            wrapper = importlib.import_module("abacus_diagnostics")
        finally:
            sys.path.remove(str(ROOT / "notebook"))

        self.assertIs(wrapper.DiagnosticReport, diagnostics.DiagnosticReport)
        self.assertIs(wrapper.StationarityStatus, diagnostics.StationarityStatus)
        self.assertIs(wrapper.diagnose_monthly, diagnostics.diagnose_monthly)
        self.assertEqual(wrapper.__all__, diagnostics.__all__)

    def test_subprocess_import_has_no_provider_or_credential_side_effects(self) -> None:
        code = textwrap.dedent(
            """
            import os
            import sys
            from pathlib import Path

            project = Path.cwd()
            sys.path[:0] = [str(project / "src"), str(project / "notebook")]
            before_environment = dict(os.environ)
            credential_names = {
                "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY",
                "FRED_API_KEY", "FRED_KEY", "HF_TOKEN", "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "AZURE_OPENAI_API_KEY",
            }
            original_getitem = os._Environ.__getitem__
            original_get = os._Environ.get
            original_contains = os._Environ.__contains__

            def guarded_getitem(self, key):
                if key in credential_names:
                    raise AssertionError("credential read during import")
                return original_getitem(self, key)

            def guarded_get(self, key, default=None):
                if key in credential_names:
                    raise AssertionError("credential read during import")
                return original_get(self, key, default)

            def guarded_contains(self, key):
                if key in credential_names:
                    raise AssertionError("credential read during import")
                return original_contains(self, key)

            os._Environ.__getitem__ = guarded_getitem
            os._Environ.get = guarded_get
            os._Environ.__contains__ = guarded_contains

            def audit(event, args):
                if event.startswith("socket.") or event in {
                    "subprocess.Popen", "os.system",
                }:
                    raise AssertionError("side effect during import: " + event)

            sys.addaudithook(audit)
            before_modules = set(sys.modules)
            try:
                import abacus_diagnostics
            finally:
                os._Environ.__getitem__ = original_getitem
                os._Environ.get = original_get
                os._Environ.__contains__ = original_contains

            after_modules = set(sys.modules)
            forbidden_prefixes = (
                "torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "statsmodels",
                "abacus_core.alfred", "abacus_core.transport", "requests", "urllib3",
                "httpx", "fredapi", "yfinance", "dotenv", "keyring", "openai",
                "anthropic", "google.auth", "azure.identity", "boto3",
            )
            forbidden_loaded = {
                name for name in after_modules
                if any(name == prefix or name.startswith(prefix + ".")
                       for prefix in forbidden_prefixes)
            }
            assert not forbidden_loaded, sorted(forbidden_loaded)
            assert os.environ == before_environment
            assert {"abacus_diagnostics", "abacus_core.diagnostics"} <= (
                after_modules - before_modules
            )
            print("DIAGNOSTICS_IMPORT_GUARD_OK")
            """
        )
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("DIAGNOSTICS_IMPORT_GUARD_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
