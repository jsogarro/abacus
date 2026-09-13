"""Offline contract tests for release-aware monthly CPI transformations."""
from __future__ import annotations

from copy import deepcopy
import importlib
from pathlib import Path
import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from abacus_core import temporal
from abacus_core import transformations
from abacus_core.temporal import EVENT_COLUMNS, validate_events


ROOT = Path(__file__).resolve().parents[2]


def event_frame(rows: list[list[object]]) -> pd.DataFrame:
    return validate_events(pd.DataFrame(rows, columns=list(EVENT_COLUMNS)))


def policy() -> transformations.TransformationPolicy:
    return transformations.TransformationPolicy(
        series="CPI",
        monthly_level="CPI_monthly_level",
        mom_fraction="CPI_mom_fraction",
        yoy_fraction="CPI_yoy_fraction",
        native_units="Index units",
        seasonal_adjustment="Seasonally Adjusted",
    )


def cpi_frame() -> pd.DataFrame:
    return event_frame([
        ["CPI", "2020-01-01", "2020-01-31", "2020-02-05", 100, "jan"],
        ["CPI", "2020-02-01", "2020-02-29", "2020-03-05", 110, "feb"],
        ["CPI", "2020-03-01", "2020-03-31", "2020-04-05", 121, "mar"],
        ["CPI", "2021-01-01", "2021-01-31", "2021-02-05", 120, "jan-next"],
    ])


class PolicyTests(TestCase):
    def test_policy_exposes_distinct_named_outputs_and_fixed_lags(self) -> None:
        configured = policy()

        self.assertEqual(
            [(item.name, item.lag_months, item.units) for item in configured.outputs],
            [
                ("CPI_monthly_level", 0, "Index units"),
                ("CPI_mom_fraction", 1, "fraction"),
                ("CPI_yoy_fraction", 12, "fraction"),
            ],
        )
        self.assertEqual(configured.source_series, "CPI")
        self.assertEqual(configured.units, "Index units")
        with self.assertRaisesRegex(transformations.TransformationError, "distinct"):
            transformations.TransformationPolicy(
                series="CPI", monthly_level="same", mom_fraction="same",
                yoy_fraction="third", native_units="Index", seasonal_adjustment="SA",
            )
        with self.assertRaisesRegex(transformations.TransformationError, "fixed"):
            transformations.TransformationPolicy(yoy_lag=11)  # type: ignore[arg-type]


class TransformationTests(TestCase):
    def test_hand_calculated_level_mom_yoy_and_operand_metadata(self) -> None:
        configured = policy()
        outputs = transformations.cpi_outputs(cpi_frame(), configured)

        self.assertEqual(outputs.monthly_level.output_id.tolist(), ["CPI_monthly_level"] * 4)
        self.assertEqual(outputs.monthly_level.value.tolist(), [100.0, 110.0, 121.0, 120.0])
        mom = outputs.mom_fraction.set_index("period_end")
        self.assertTrue(pd.isna(mom.loc[pd.Timestamp("2020-01-31"), "value"]))
        self.assertAlmostEqual(mom.loc[pd.Timestamp("2020-02-29"), "value"], 0.1)
        self.assertAlmostEqual(mom.loc[pd.Timestamp("2020-03-31"), "value"], 0.1)
        self.assertTrue(pd.isna(mom.loc[pd.Timestamp("2021-01-31"), "value"]))

        yoy = outputs.yoy_fraction.set_index("period_end")
        self.assertAlmostEqual(yoy.loc[pd.Timestamp("2021-01-31"), "value"], 0.2)
        self.assertEqual(yoy.loc[pd.Timestamp("2021-01-31"), "lag_months"], 12)
        self.assertEqual(yoy.loc[pd.Timestamp("2021-01-31"), "units"], "fraction")
        self.assertEqual(yoy.loc[pd.Timestamp("2021-01-31"), "seasonal_adjustment"], "Seasonally Adjusted")

        feb = mom.loc[pd.Timestamp("2020-02-29")]
        self.assertEqual(feb["denominator_period_start"], pd.Timestamp("2020-01-01"))
        self.assertEqual(feb["denominator_period_end"], pd.Timestamp("2020-01-31"))
        self.assertEqual(feb["numerator_version"], "feb")
        self.assertEqual(feb["denominator_version"], "jan")
        self.assertEqual(feb["version"], "feb|jan")
        self.assertEqual(feb["numerator_known_at"], pd.Timestamp("2020-03-05"))
        self.assertEqual(feb["denominator_known_at"], pd.Timestamp("2020-02-05"))
        self.assertEqual(feb["known_at"], pd.Timestamp("2020-03-05"))

    def test_delayed_denominator_availability_is_the_derived_clock(self) -> None:
        frame = event_frame([
            ["CPI", "2020-01-01", "2020-01-31", "2020-04-10", 100, "jan-delayed"],
            ["CPI", "2020-02-01", "2020-02-29", "2020-03-10", 110, "feb"],
        ])
        result = transformations.transform_monthly(frame, policy(), output="mom_fraction")
        row = result.loc[result["period_end"] == pd.Timestamp("2020-02-29")].iloc[0]

        self.assertAlmostEqual(row["value"], 0.1)
        self.assertEqual(row["known_at"], pd.Timestamp("2020-04-10"))
        self.assertEqual(row["numerator_known_at"], pd.Timestamp("2020-03-10"))
        self.assertEqual(row["denominator_known_at"], pd.Timestamp("2020-04-10"))

    def test_missing_and_nonpositive_denominators_are_explicit_and_finite(self) -> None:
        missing = event_frame([
            ["CPI", "2020-02-01", "2020-02-29", "2020-03-05", 110, "feb"],
        ])
        missing_result = transformations.transform_monthly(missing, policy(), output="mom_fraction")
        missing_row = missing_result.iloc[0]
        self.assertTrue(bool(missing_row["missing"]))
        self.assertEqual(missing_row["missing_reason"], "missing_denominator")
        self.assertTrue(pd.isna(missing_row["value"]))
        self.assertTrue(pd.isna(missing_row["known_at"]))
        self.assertEqual(missing_row["denominator_period_start"], pd.Timestamp("2020-01-01"))
        self.assertEqual(missing_row["denominator_period_end"], pd.Timestamp("2020-01-31"))
        self.assertTrue(pd.isna(missing_row["denominator_known_at"]))

        for denominator_value in (0, -1):
            frame = event_frame([
                ["CPI", "2020-01-01", "2020-01-31", "2020-02-05", denominator_value, "jan"],
                ["CPI", "2020-02-01", "2020-02-29", "2020-03-05", 110, "feb"],
            ])
            result = transformations.transform_monthly(frame, policy(), output="mom_fraction")
            row = result.loc[result["period_end"] == pd.Timestamp("2020-02-29")].iloc[0]
            with self.subTest(denominator=denominator_value):
                self.assertTrue(bool(row["missing"]))
                self.assertEqual(row["missing_reason"], "nonpositive_denominator")
                self.assertTrue(pd.isna(row["value"]))
                self.assertFalse(np.isinf(result["value"].to_numpy(dtype=float)).any())
                self.assertEqual(row["known_at"], pd.Timestamp("2020-03-05"))

    def test_first_truth_and_latest_asof_revision_and_origin_are_distinct(self) -> None:
        frame = event_frame([
            ["CPI", "2020-01-01", "2020-01-31", "2020-02-10", 100, "jan-initial"],
            ["CPI", "2020-01-01", "2020-01-31", "2020-04-10", 150, "jan-revised"],
            ["CPI", "2020-02-01", "2020-02-29", "2020-03-15", 110, "feb"],
            ["CPI", "2021-01-01", "2021-01-31", "2021-02-10", 120, "jan-next"],
        ])
        first = transformations.transform_monthly(frame, policy(), output="yoy_fraction")
        early = transformations.transform_monthly(
            frame, policy(), output="monthly_level", selection="latest_asof", origin="2020-03-20"
        )
        later = transformations.transform_monthly(
            frame, policy(), output="yoy_fraction", selection="latest_asof", origin="2021-05-01"
        )

        first_row = first.loc[first["period_end"] == pd.Timestamp("2021-01-31")].iloc[0]
        later_row = later.loc[later["period_end"] == pd.Timestamp("2021-01-31")].iloc[0]
        early_jan = early.loc[early["period_end"] == pd.Timestamp("2020-01-31")].iloc[0]
        self.assertAlmostEqual(first_row["value"], 0.2)
        self.assertEqual(first_row["denominator_version"], "jan-initial")
        self.assertAlmostEqual(later_row["value"], 120 / 150 - 1)
        self.assertEqual(later_row["denominator_version"], "jan-revised")
        self.assertEqual(early_jan["value"], 100.0)
        self.assertEqual(early["origin"].dropna().unique().tolist(), [pd.Timestamp("2020-03-20")])

        with self.assertRaisesRegex(transformations.TransformationError, "explicit origin"):
            transformations.transform_monthly(frame, policy(), selection="latest_asof")

    def test_latest_asof_delegates_to_temporal_selector_and_honors_tombstones(self) -> None:
        from abacus_core.alfred import normalize_alfred_observations

        frame = normalize_alfred_observations(
            "CPI",
            [
                {"date": "2020-01-01", "realtime_start": "2020-02-10",
                 "realtime_end": "2020-03-09", "value": 100},
                {"date": "2020-01-01", "realtime_start": "2020-03-10",
                 "realtime_end": "9999-12-31", "value": "."},
            ],
            native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month",
        )
        with patch.object(transformations, "events_asof", wraps=temporal.events_asof) as selector:
            before_withdrawal = transformations.transform_monthly(
                frame, policy(), selection="latest_asof", origin="2020-03-10"
            )
            after_withdrawal = transformations.transform_monthly(
                frame, policy(), selection="latest_asof", origin="2020-03-11"
            )

        self.assertEqual(selector.call_count, 2)
        self.assertEqual(before_withdrawal.value.tolist(), [100.0])
        self.assertTrue(after_withdrawal.empty)

    def test_inputs_and_past_asof_outputs_are_isolated_from_future_rows(self) -> None:
        frame = cpi_frame()
        before = deepcopy(frame)
        baseline = transformations.cpi_outputs(
            frame, policy(), selection="latest_asof", origin="2021-03-01"
        )
        future = pd.concat([
            frame,
            event_frame([["CPI", "2022-01-01", "2022-01-31", "2025-01-01", 9999, "future"]]),
        ], ignore_index=True)
        isolated = transformations.cpi_outputs(
            future, policy(), selection="latest_asof", origin="2021-03-01"
        )

        assert_frame_equal(frame, before)
        for left, right in (
            (baseline.monthly_level, isolated.monthly_level),
            (baseline.mom_fraction, isolated.mom_fraction),
            (baseline.yoy_fraction, isolated.yoy_fraction),
        ):
            assert_frame_equal(left, right)

    def test_existing_monthly_yoy_target_path_remains_available_and_horizon_one(self) -> None:
        frame = event_frame([
            ["CPI", "2020-01-01", "2020-01-31", "2020-02-05", 100, "jan"],
            ["CPI", "2021-01-01", "2021-01-31", "2021-02-05", 120, "jan-next"],
        ])
        index = pd.date_range("2020-01-31", "2021-01-31", freq="ME")
        result = temporal.monthly_targets(frame, index, "CPI")

        position = index.get_loc(pd.Timestamp("2020-12-31"))
        self.assertAlmostEqual(result["y"][position], 0.2)
        self.assertEqual(result["lead"], 1)
        self.assertEqual(result["version"][position], "jan-next|jan")


class WrapperTests(TestCase):
    def test_notebook_wrapper_reexports_shared_objects(self) -> None:
        sys.path.insert(0, str(ROOT / "notebook"))
        try:
            wrapper = importlib.import_module("abacus_transformations")
        finally:
            sys.path.remove(str(ROOT / "notebook"))

        self.assertIs(wrapper.transform_monthly, transformations.transform_monthly)
        self.assertIs(wrapper.cpi_outputs, transformations.cpi_outputs)
        self.assertIs(wrapper.TransformationPolicy, transformations.TransformationPolicy)
        self.assertEqual(set(wrapper.__all__), set(transformations.__all__))

    def test_wrapper_import_has_no_model_or_filesystem_side_effect(self) -> None:
        code = """
import sys
from pathlib import Path
project = Path.cwd()
sys.path[:0] = [str(project / 'src'), str(project / 'notebook')]
before = set(sys.modules)
import abacus_transformations
assert not {'torch', 'tensorflow', 'sklearn', 'xgboost', 'lightgbm', 'statsmodels'} & set(sys.modules)
assert {'abacus_transformations', 'abacus_core.transformations'} <= set(sys.modules) - before
print('TRANSFORM_WRAPPER_IMPORT_OK')
"""
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TRANSFORM_WRAPPER_IMPORT_OK", result.stdout)


if __name__ == "__main__":
    import unittest

    unittest.main()
