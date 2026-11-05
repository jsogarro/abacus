"""Offline acceptance tests for release-aware monthly alignment."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from abacus_core import alignment
from abacus_core.temporal import EVENT_COLUMNS, validate_events


def events(rows: list[list[object]]) -> pd.DataFrame:
    return validate_events(pd.DataFrame(rows, columns=list(EVENT_COLUMNS)))


def policy(series: str, cadence: str, mode: str, period: str,
           cross: str = "not_applicable") -> alignment.AlignmentPolicy:
    return alignment.AlignmentPolicy(
        series=series, native_cadence=cadence, mode=mode,
        period_policy=period, cross_month_week=cross)


class AlignmentPolicyTests(TestCase):
    def test_policy_rejects_incompatible_modes_and_week_rules(self) -> None:
        with self.assertRaisesRegex(alignment.AlignmentError, "mode"):
            policy("X", "M", "mean", "calendar_month")
        with self.assertRaisesRegex(alignment.AlignmentError, "Weekly"):
            policy("X", "W", "sum", "week_ending_saturday")
        with self.assertRaisesRegex(alignment.AlignmentError, "Point"):
            policy("X", "W", "last", "monday_point", "end_date")

    def test_monthly_passthrough_is_exact_and_explicitly_missing(self) -> None:
        frame = events([
            ["CPI", "2020-01-01", "2020-01-31", "2020-01-31", 100, "jan"],
            ["CPI", "2020-02-01", "2020-02-29", "2020-02-29", 101, "feb"],
        ])
        result = alignment.align_monthly(
            frame, ["2020-01-31", "2020-02-29", "2020-03-31"],
            {"CPI": policy("CPI", "M", "passthrough", "calendar_month")})
        self.assertEqual(result.loc[0, "value"], 100.)
        self.assertEqual(result.loc[0, "version"], "jan")
        self.assertEqual(result.loc[0, "release_age_days"], 0)
        self.assertEqual(result.loc[1, "value"], 101.)
        self.assertEqual(result.loc[1, "version"], "feb")
        self.assertTrue(bool(result.loc[2, "missing"]))
        self.assertTrue(pd.isna(result.loc[2, "value"]))
        self.assertEqual(result.loc[2, "observed_count"], 0)

    def test_within_period_release_is_aligned_when_month_is_complete(self) -> None:
        frame = events([[
            "MICH", "1999-02-01", "1999-02-28", "1999-02-27", 4.2, "1999-02-26"
        ]])
        result = alignment.align_monthly(
            frame, ["1999-01-31", "1999-02-28"],
            {"MICH": policy("MICH", "M", "passthrough", "calendar_month")})
        self.assertTrue(bool(result.loc[0, "missing"]))
        self.assertFalse(bool(result.loc[1, "missing"]))
        self.assertEqual(result.loc[1, "value"], 4.2)
        self.assertEqual(result.loc[1, "known_at"], pd.Timestamp("1999-02-27"))

    def test_quarterly_last_released_carries_only_released_periods_and_ages(self) -> None:
        frame = events([
            ["GDP", "2020-01-01", "2020-03-31", "2020-04-30", 300, "q1"],
            ["GDP", "2020-04-01", "2020-06-30", "2020-07-31", 310, "q2"],
        ])
        result = alignment.align_monthly(
            frame, ["2020-03-31", "2020-04-30", "2020-07-31"],
            {"GDP": policy("GDP", "Q", "last_released", "calendar_quarter")})
        self.assertTrue(bool(result.loc[0, "missing"]))
        self.assertEqual(result.loc[1, "value"], 300.)
        self.assertEqual(result.loc[1, "period_end"], pd.Timestamp("2020-03-31"))
        self.assertEqual(result.loc[1, "economic_period_age_days"], 30)
        self.assertEqual(result.loc[2, "value"], 310.)

    def test_daily_mean_sum_and_last_are_calculated_from_available_rows(self) -> None:
        rows = [
            ["DMEAN", "2020-01-02", "2020-01-02", "2020-01-03", 2, "a"],
            ["DMEAN", "2020-01-03", "2020-01-03", "2020-01-04", "4", "b"],
            ["DSUM", "2020-01-02", "2020-01-02", "2020-01-03", 2, "a"],
            ["DSUM", "2020-01-03", "2020-01-03", "2020-01-04", 4, "b"],
            ["DLAST", "2020-01-02", "2020-01-02", "2020-01-03", 2, "a"],
            ["DLAST", "2020-01-03", "2020-01-03", "2020-01-04", 4, "b"],
        ]
        frame = events(rows)
        result = alignment.align_monthly(
            frame, ["2020-01-31"], {
                "DMEAN": policy("DMEAN", "D", "mean", "observation_day"),
                "DSUM": policy("DSUM", "D", "sum", "observation_day"),
                "DLAST": policy("DLAST", "D", "last", "observation_day"),
            })
        by_series = result.set_index("series")
        self.assertEqual(by_series.loc["DMEAN", "value"], 3.)
        self.assertEqual(by_series.loc["DSUM", "value"], 6.)
        self.assertEqual(by_series.loc["DLAST", "value"], 4.)
        self.assertEqual(by_series.loc["DMEAN", "observed_count"], 2)
        self.assertEqual(by_series.loc["DMEAN", "observed_span_days"], 2)
        self.assertEqual(by_series.loc["DMEAN", "coverage"],
                         "observed_count_and_span_not_assumed_completeness")

    def test_weekly_cross_month_policies_are_explicit(self) -> None:
        frame = events([
            ["WEX", "2020-01-26", "2020-02-01", "2020-02-04", 10, "cross"],
            ["WEX", "2020-02-02", "2020-02-08", "2020-02-10", 20, "inside"],
            ["WEND", "2020-01-30", "2020-02-03", "2020-02-04", 30, "end"],
            ["WPOINT", "2020-02-05", "2020-02-05", "2020-02-06", 40, "point"],
        ])
        result = alignment.align_monthly(
            frame, ["2020-02-29"], {
                "WEX": policy("WEX", "W", "sum", "week_ending_saturday", "exclude"),
                "WEND": policy("WEND", "W", "sum", "week_ending_saturday", "end_date"),
                "WPOINT": policy("WPOINT", "W", "last", "monday_point", "point_date"),
            })
        by_series = result.set_index("series")
        self.assertEqual(by_series.loc["WEX", "value"], 20.)
        self.assertEqual(by_series.loc["WEND", "value"], 30.)
        self.assertEqual(by_series.loc["WPOINT", "value"], 40.)

    def test_revision_to_old_period_changes_only_after_its_release(self) -> None:
        frame = events([
            ["D", "2020-02-15", "2020-02-15", "2020-02-20", 10, "old"],
            ["D", "2020-02-15", "2020-02-15", "2020-03-10", 20, "revision"],
        ])
        result = alignment.align_monthly(
            frame, ["2020-02-29"],
            {"D": policy("D", "D", "last", "observation_day")})
        self.assertEqual(result.value.tolist(), [10.])
        self.assertEqual(result.version.tolist(), ["old"])
        later = alignment.events_asof(frame, "2020-03-31")
        self.assertEqual(later.value.tolist(), [20.])
        self.assertEqual(later.version.tolist(), ["revision"])

    def test_missing_rows_irregular_origins_and_filter_mutation_are_not_silent(self) -> None:
        frame = events([["D", "2020-01-15", "2020-01-15", "2020-02-10", 20, "revision"]])
        with self.assertRaisesRegex(alignment.AlignmentError, "unique and increasing"):
            alignment.align_monthly(frame, ["2020-01-31", "2020-01-31"],
                                     {"D": policy("D", "D", "last", "observation_day")})
        missing = alignment.align_monthly(
            frame, ["2020-01-31"],
            {"D": policy("D", "D", "last", "observation_day")})
        self.assertTrue(bool(missing.loc[0, "missing"]))

        history = events([
            ["D", "2020-01-15", "2020-01-15", "2020-01-20", 10, "old"],
            ["D", "2020-01-15", "2020-01-15", "2020-02-10", 20, "revision"],
        ])
        current = alignment.align_monthly(
            history, ["2020-01-31"],
            {"D": policy("D", "D", "mean", "observation_day")})
        with patch("abacus_core.alignment.events_asof",
                   side_effect=lambda data, origin: validate_events(data)):
            mutated = alignment.align_monthly(
                history, ["2020-01-31"],
                {"D": policy("D", "D", "mean", "observation_day")})
        self.assertNotEqual(current.loc[0, "value"], mutated.loc[0, "value"])


class AlignMonthlyAsofTests(TestCase):
    """D-044 for a lagged-feature read: one forecast origin, several past periods."""

    def test_a_period_becomes_available_once_asof_reaches_its_release_date(self) -> None:
        # January's value is released February 15 -- not at January's own end.
        frame = events([
            ["CPI", "2020-01-01", "2020-01-31", "2020-02-15", 100., "jan"],
        ])
        cpi_policy = {"CPI": policy("CPI", "M", "passthrough", "calendar_month")}
        at_january_end = alignment.align_monthly_asof(
            frame, "2020-01-31", ["2020-01-31"], cpi_policy)
        self.assertTrue(bool(at_january_end.loc[0, "missing"]))

        at_february_end = alignment.align_monthly_asof(
            frame, "2020-02-29", ["2020-01-31"], cpi_policy)
        self.assertFalse(bool(at_february_end.loc[0, "missing"]))
        self.assertEqual(at_february_end.loc[0, "value"], 100.)

    def test_a_revision_released_after_asof_does_not_appear_at_any_period(self) -> None:
        frame = events([
            ["CPI", "2020-01-01", "2020-01-31", "2020-02-15", 100., "jan"],
            ["CPI", "2020-01-01", "2020-01-31", "2020-09-15", 105., "jan-revised"],
        ])
        cpi_policy = {"CPI": policy("CPI", "M", "passthrough", "calendar_month")}
        result = alignment.align_monthly_asof(frame, "2020-02-29", ["2020-01-31"], cpi_policy)
        self.assertEqual(result.loc[0, "value"], 100.)  # not the September revision

    def test_one_asof_reads_several_periods_in_one_call(self) -> None:
        frame = events([
            ["CPI", "2020-01-01", "2020-01-31", "2020-02-15", 100., "jan"],
            ["CPI", "2020-02-01", "2020-02-29", "2020-03-16", 101., "feb"],
        ])
        cpi_policy = {"CPI": policy("CPI", "M", "passthrough", "calendar_month")}
        result = alignment.align_monthly_asof(
            frame, "2020-03-31", ["2020-01-31", "2020-02-29", "2020-03-31"], cpi_policy)
        self.assertEqual(result["value"].tolist()[:2], [100., 101.])
        self.assertTrue(bool(result.loc[2, "missing"]))  # March itself: not released by March 31

    def test_rejects_the_same_validation_failures_as_align_monthly(self) -> None:
        frame = events([["CPI", "2020-01-01", "2020-01-31", "2020-02-15", 100., "jan"]])
        cpi_policy = {"CPI": policy("CPI", "M", "passthrough", "calendar_month")}
        with self.assertRaisesRegex(alignment.AlignmentError, "unique and increasing"):
            alignment.align_monthly_asof(frame, "2020-02-29", ["2020-01-31", "2020-01-31"], cpi_policy)
        with self.assertRaisesRegex(alignment.AlignmentError, "policy"):
            alignment.align_monthly_asof(frame, "2020-02-29", ["2020-01-31"], {})


if __name__ == "__main__":
    import unittest

    unittest.main()
