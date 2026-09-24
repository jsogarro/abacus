"""Offline parity checks for the notebook alignment compatibility module."""
from __future__ import annotations

from unittest import TestCase

import pandas as pd

import abacus_alignment as notebook_alignment
from abacus_core import alignment as shared_alignment
from abacus_core.temporal import EVENT_COLUMNS, validate_events


ORIGINS = ["2020-01-31", "2020-02-29"]


def typed_fixture() -> pd.DataFrame:
    """Build a validated M/Q/D/W event fixture with a later missing month."""
    return validate_events(pd.DataFrame([
        ["M_SERIES", "2020-01-01", "2020-01-31", "2020-01-31", 101, "m-jan"],
        ["Q_SERIES", "2019-10-01", "2019-12-31", "2020-01-15", 201, "q-q4"],
        ["D_SERIES", "2020-01-02", "2020-01-02", "2020-01-03", 2, "d-02"],
        ["D_SERIES", "2020-01-03", "2020-01-03", "2020-01-04", 4, "d-03"],
        ["W_SERIES", "2020-01-04", "2020-01-10", "2020-01-11", 7, "w-10"],
        ["W_SERIES", "2020-01-11", "2020-01-17", "2020-01-18", 8, "w-17"],
    ], columns=list(EVENT_COLUMNS)))


def policies() -> dict[str, notebook_alignment.AlignmentPolicy]:
    return {
        "M_SERIES": notebook_alignment.AlignmentPolicy(
            series="M_SERIES", native_cadence="M", mode="passthrough",
            period_policy="calendar_month"),
        "Q_SERIES": notebook_alignment.AlignmentPolicy(
            series="Q_SERIES", native_cadence="Q", mode="last_released",
            period_policy="calendar_quarter"),
        "D_SERIES": notebook_alignment.AlignmentPolicy(
            series="D_SERIES", native_cadence="D", mode="mean",
            period_policy="observation_day"),
        "W_SERIES": notebook_alignment.AlignmentPolicy(
            series="W_SERIES", native_cadence="W", mode="sum",
            period_policy="week_ending_saturday", cross_month_week="exclude"),
    }


class AlignmentWrapperTests(TestCase):
    def test_wrapper_exports_exact_shared_objects(self) -> None:
        self.assertIs(notebook_alignment.AlignmentError, shared_alignment.AlignmentError)
        self.assertIs(notebook_alignment.AlignmentPolicy, shared_alignment.AlignmentPolicy)
        self.assertIs(notebook_alignment.ALIGNMENT_COLUMNS,
                      shared_alignment.ALIGNMENT_COLUMNS)
        self.assertIs(notebook_alignment.align_monthly, shared_alignment.align_monthly)

    def test_wrapper_alignment_matches_direct_alignment_for_typed_m_q_d_w_fixture(self) -> None:
        frame = typed_fixture()
        declared = policies()

        direct = shared_alignment.align_monthly(frame, ORIGINS, declared)
        wrapped = notebook_alignment.align_monthly(frame, ORIGINS, declared)

        pd.testing.assert_frame_equal(wrapped, direct)
        self.assertEqual(wrapped.attrs, direct.attrs)
        self.assertEqual(tuple(wrapped.columns), notebook_alignment.ALIGNMENT_COLUMNS)
        self.assertEqual(wrapped.groupby("series", sort=False).size().to_dict(), {
            "M_SERIES": 2, "Q_SERIES": 2, "D_SERIES": 2, "W_SERIES": 2,
        })

    def test_wrapper_preserves_missing_age_and_coverage_fields(self) -> None:
        result = notebook_alignment.align_monthly(typed_fixture(), ORIGINS, policies())
        by_key = result.set_index(["series", "origin"])

        monthly = by_key.loc[("M_SERIES", pd.Timestamp("2020-01-31"))]
        self.assertFalse(bool(monthly["missing"]))
        self.assertEqual(monthly["value"], 101.0)
        self.assertEqual(monthly["economic_period_age_days"], 0)
        self.assertEqual(monthly["release_age_days"], 0)

        quarterly = by_key.loc[("Q_SERIES", pd.Timestamp("2020-02-29"))]
        self.assertFalse(bool(quarterly["missing"]))
        self.assertEqual(quarterly["economic_period_age_days"], 60)
        self.assertEqual(quarterly["release_age_days"], 45)

        daily = by_key.loc[("D_SERIES", pd.Timestamp("2020-01-31"))]
        self.assertEqual(daily["value"], 3.0)
        self.assertEqual(daily["observed_count"], 2)
        self.assertEqual(daily["observed_span_days"], 2)
        self.assertEqual(daily["economic_period_age_days"], 28)
        self.assertEqual(daily["release_age_days"], 27)

        weekly = by_key.loc[("W_SERIES", pd.Timestamp("2020-01-31"))]
        self.assertEqual(weekly["value"], 15.0)
        self.assertEqual(weekly["observed_count"], 2)
        self.assertEqual(weekly["observed_span_days"], 14)
        self.assertEqual(weekly["economic_period_age_days"], 14)
        self.assertEqual(weekly["release_age_days"], 13)
        self.assertEqual(weekly["coverage"],
                         "observed_count_and_span_not_assumed_completeness")

        missing = by_key.loc[("M_SERIES", pd.Timestamp("2020-02-29"))]
        self.assertTrue(bool(missing["missing"]))
        self.assertTrue(pd.isna(missing["value"]))
        self.assertEqual(missing["observed_count"], 0)
        self.assertEqual(missing["observed_span_days"], 0)
        self.assertEqual(missing["coverage"],
                         "observed_count_and_span_not_assumed_completeness")

    def test_wrapper_rejects_malformed_policies_and_origins(self) -> None:
        invalid_policies = [
            {"series": "X", "native_cadence": "M", "mode": "mean",
             "period_policy": "calendar_month"},
            {"series": "X", "native_cadence": "W", "mode": "sum",
             "period_policy": "week_ending_saturday"},
            {"series": "X", "native_cadence": "W", "mode": "last",
             "period_policy": "monday_point", "cross_month_week": "end_date"},
        ]
        for values in invalid_policies:
            with self.subTest(values=values), self.assertRaises(notebook_alignment.AlignmentError):
                notebook_alignment.AlignmentPolicy(**values)

        policy = policies()["D_SERIES"]
        frame = typed_fixture()
        for origins in ([], ["2020-01-31", "2020-01-31"],
                        ["2020-02-29", "2020-01-31"], ["2020-01-30"]):
            with self.subTest(origins=origins), self.assertRaises(notebook_alignment.AlignmentError):
                notebook_alignment.align_monthly(frame, origins, {"D_SERIES": policy})


if __name__ == "__main__":
    import unittest

    unittest.main()
