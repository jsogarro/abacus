"""Tests for the Task 5.2.1 full-pool lagged feature table."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core.alignment import AlignmentPolicy
from abacus_core.benchmarks.features import (
    build_origin_safe_pool_feature_table,
    build_pool_feature_table,
    fourier2,
    lag_coverage,
)


class FourierTests(unittest.TestCase):
    def test_shape_and_annual_period(self) -> None:
        periods = pd.period_range("1990-01", periods=36, freq="M")
        values = fourier2(periods)
        self.assertEqual(values.shape, (36, 4))
        np.testing.assert_allclose(values[0], values[12])
        np.testing.assert_allclose(values[5], values[17])

    def test_known_values_at_january(self) -> None:
        # month = 1: angle = 2*pi*harmonic/12, i.e. pi/6 at harmonic 1 and pi/3 at harmonic 2.
        periods = pd.period_range("2000-01", periods=1, freq="M")
        values = fourier2(periods)
        expected = [np.sin(np.pi / 6), np.cos(np.pi / 6), np.sin(np.pi / 3), np.cos(np.pi / 3)]
        np.testing.assert_allclose(values[0], expected, atol=1e-12)


class BuildPoolFeatureTableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = pd.period_range("2000-01", periods=12, freq="M")
        self.history = pd.DataFrame(
            {"A": np.arange(12, dtype=float), "B": np.arange(100, 112, dtype=float)},
            index=self.index,
        )

    def test_column_names_and_shape(self) -> None:
        table = build_pool_feature_table(self.history, ["A", "B"], lags=3)
        expected = {
            "A__lag0", "A__lag1", "A__lag2", "B__lag0", "B__lag1", "B__lag2",
            "sin_1", "cos_1", "sin_2", "cos_2",
        }
        self.assertEqual(set(table.columns), expected)
        self.assertEqual(len(table), 12)
        self.assertTrue(table.index.equals(self.index))

    def test_lag_zero_is_the_contemporaneous_value(self) -> None:
        table = build_pool_feature_table(self.history, ["A"], lags=2)
        np.testing.assert_allclose(table["A__lag0"].to_numpy(), self.history["A"].to_numpy())

    def test_lags_shift_forward_and_the_earliest_rows_are_nan(self) -> None:
        table = build_pool_feature_table(self.history, ["A"], lags=3)
        np.testing.assert_allclose(table["A__lag1"].to_numpy()[1:], self.history["A"].to_numpy()[:-1])
        self.assertTrue(np.isnan(table["A__lag1"].iloc[0]))
        self.assertTrue(np.isnan(table["A__lag2"].iloc[0]))
        self.assertTrue(np.isnan(table["A__lag2"].iloc[1]))
        # Missing lags are never imputed: exactly the rows before the lag
        # existed are NaN, and nothing past that.
        self.assertFalse(np.isnan(table["A__lag2"].iloc[2:]).any())

    def test_one_node_does_not_see_another_nodes_history(self) -> None:
        table = build_pool_feature_table(self.history, ["A", "B"], lags=2)
        np.testing.assert_allclose(table["B__lag0"].to_numpy(), self.history["B"].to_numpy())
        self.assertFalse(np.allclose(table["A__lag0"].to_numpy(), table["B__lag0"].to_numpy()))

    def test_calendar_columns_do_not_depend_on_the_node_values(self) -> None:
        shifted_history = self.history + 1000.0
        table_a = build_pool_feature_table(self.history, ["A", "B"], lags=1)
        table_b = build_pool_feature_table(shifted_history, ["A", "B"], lags=1)
        for column in ("sin_1", "cos_1", "sin_2", "cos_2"):
            np.testing.assert_allclose(table_a[column].to_numpy(), table_b[column].to_numpy())

    def test_rejects_duplicate_or_empty_node_ids(self) -> None:
        with self.assertRaises(ValueError):
            build_pool_feature_table(self.history, [], lags=2)
        with self.assertRaises(ValueError):
            build_pool_feature_table(self.history, ["A", "A"], lags=2)

    def test_rejects_a_node_missing_from_the_history(self) -> None:
        with self.assertRaises(ValueError):
            build_pool_feature_table(self.history, ["A", "C"], lags=2)

    def test_rejects_a_non_monthly_or_gappy_index(self) -> None:
        daily = self.history.copy()
        daily.index = pd.period_range("2000-01-01", periods=12, freq="D")
        with self.assertRaises(ValueError):
            build_pool_feature_table(daily, ["A", "B"], lags=2)

        gappy = self.history.drop(self.history.index[5])
        with self.assertRaises(ValueError):
            build_pool_feature_table(gappy, ["A", "B"], lags=2)

    def test_rejects_a_non_positive_lag_count(self) -> None:
        with self.assertRaises(ValueError):
            build_pool_feature_table(self.history, ["A"], lags=0)
        with self.assertRaises(ValueError):
            build_pool_feature_table(self.history, ["A"], lags=-1)


class BuildOriginSafePoolFeatureTableTests(unittest.TestCase):
    """D-044 for a lagged read: each origin's own row uses only what it knew, for every lag."""

    @staticmethod
    def _event(month: str, value: float, known_at: str, version: str) -> dict[str, object]:
        start = pd.Timestamp(f"{month}-01")
        end = start + pd.offsets.MonthEnd(0)
        return {
            "series": "S", "period_start": start, "period_end": end,
            "known_at": pd.Timestamp(known_at), "value": value, "version": version,
        }

    def setUp(self) -> None:
        self.policy = AlignmentPolicy(
            series="S", native_cadence="M", mode="passthrough", period_policy="calendar_month",
        )
        self.events = pd.DataFrame([
            # January is released February 15 -- not at January's own end.
            self._event("2000-01", 100.0, "2000-02-15", "v1"),
            self._event("2000-01", 105.0, "2000-09-15", "v1-revised"),  # a later revision
            self._event("2000-02", 102.0, "2000-03-16", "v1"),
            self._event("2000-03", 103.0, "2000-04-17", "v1"),
            self._event("2000-04", 104.0, "2000-05-15", "v1"),
            self._event("2000-05", 105.5, "2000-06-15", "v1"),
            self._event("2000-06", 106.0, "2000-07-17", "v1"),
            # 2000-07 has no event at all: unpublished even at the last origin below.
        ])

    def test_an_origin_before_release_sees_the_period_as_missing(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-06-30", freq="ME")
        table = build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=1)
        self.assertTrue(pd.isna(table.loc[pd.Period("2000-01", "M"), "S__lag0"]))

    def test_a_lag_becomes_available_once_a_later_origin_has_seen_the_release(self) -> None:
        """The bug this replaces: January's own release (Feb 15) must reach February's lag1, not stay NaN forever."""
        origins = pd.date_range("2000-01-31", "2000-06-30", freq="ME")
        table = build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=2)
        self.assertEqual(float(table.loc[pd.Period("2000-02", "M"), "S__lag1"]), 100.0)

    def test_a_revision_released_after_an_origin_does_not_move_that_origins_row(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-06-30", freq="ME")
        table = build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=3)
        # February's lag1 and March's lag2 both read January as known by each
        # of them (released Feb 15, revised later in September) -- both see
        # the first release, neither the revision.
        self.assertEqual(float(table.loc[pd.Period("2000-02", "M"), "S__lag1"]), 100.0)
        self.assertEqual(float(table.loc[pd.Period("2000-03", "M"), "S__lag2"]), 100.0)

    def test_a_later_origin_does_see_the_revision_once_its_own_asof_passes_it(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-09-30", freq="ME")
        # lag7 at the August origin and lag8 at the September origin both read
        # January; only the September origin's asof (Sep 30) is past the
        # revision's own release date (Sep 15).
        table = build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=9)
        self.assertEqual(float(table.loc[pd.Period("2000-08", "M"), "S__lag7"]), 100.0)
        self.assertEqual(float(table.loc[pd.Period("2000-09", "M"), "S__lag8"]), 105.0)

    def test_an_origins_row_does_not_depend_on_how_far_the_call_extends(self) -> None:
        short = build_origin_safe_pool_feature_table(
            self.events, pd.date_range("2000-01-31", "2000-03-31", freq="ME"), ["S"], {"S": self.policy}, lags=2,
        )
        long = build_origin_safe_pool_feature_table(
            self.events, pd.date_range("2000-01-31", "2000-06-30", freq="ME"), ["S"], {"S": self.policy}, lags=2,
        )
        self.assertEqual(
            float(short.loc[pd.Period("2000-02", "M"), "S__lag1"]),
            float(long.loc[pd.Period("2000-02", "M"), "S__lag1"]),
        )

    def test_publication_lag_nan_is_preserved(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-07-31", freq="ME")
        table = build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=1)
        self.assertTrue(pd.isna(table.loc[pd.Period("2000-07", "M"), "S__lag0"]))

    def test_calendar_columns_are_present(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-03-31", freq="ME")
        table = build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=1)
        for column in ("sin_1", "cos_1", "sin_2", "cos_2"):
            self.assertIn(column, table.columns)

    def test_rejects_duplicate_or_empty_node_ids(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-03-31", freq="ME")
        with self.assertRaises(ValueError):
            build_origin_safe_pool_feature_table(self.events, origins, [], {"S": self.policy}, lags=1)
        with self.assertRaises(ValueError):
            build_origin_safe_pool_feature_table(self.events, origins, ["S", "S"], {"S": self.policy}, lags=1)

    def test_rejects_a_node_missing_from_policies(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-03-31", freq="ME")
        with self.assertRaises(ValueError):
            build_origin_safe_pool_feature_table(self.events, origins, ["S", "T"], {"S": self.policy}, lags=1)

    def test_rejects_a_non_positive_lag_count(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-03-31", freq="ME")
        with self.assertRaises(ValueError):
            build_origin_safe_pool_feature_table(self.events, origins, ["S"], {"S": self.policy}, lags=0)


class LagCoverageTests(unittest.TestCase):
    def test_records_present_and_absent_lags_and_flags_a_dark_node(self) -> None:
        frame = pd.DataFrame({
            "A__lag0": [np.nan, 1.0],
            "A__lag1": [2.0, np.nan],
            "A__lag2": [np.nan, np.nan],
            "B__lag0": [np.nan, 9.0],
            "B__lag1": [np.nan, 9.0],
            "sin_1": [0.0, 1.0],
        })
        coverage = lag_coverage(frame, rows=[0])
        by_node = coverage.set_index("node")
        self.assertEqual(list(coverage["node"]), ["A", "B"])
        self.assertEqual(int(by_node.loc["A", "n_present"]), 1)
        self.assertEqual(by_node.loc["A", "present_lags"], "1")
        self.assertEqual(by_node.loc["A", "absent_lags"], "0;2")
        self.assertTrue(bool(by_node.loc["A", "live"]))
        self.assertEqual(int(by_node.loc["B", "n_present"]), 0)
        self.assertEqual(by_node.loc["B", "absent_lags"], "0;1")
        self.assertFalse(bool(by_node.loc["B", "live"]))
        self.assertNotIn("sin_1", coverage["node"].tolist())

    def test_a_later_row_does_not_make_an_unasked_lag_present(self) -> None:
        frame = pd.DataFrame({"A__lag0": [np.nan, 1.0]})
        coverage = lag_coverage(frame, rows=[0])
        self.assertFalse(bool(coverage.iloc[0]["live"]))
        self.assertTrue(bool(lag_coverage(frame, rows=[1]).iloc[0]["live"]))

    def test_a_position_outside_the_frame_raises(self) -> None:
        frame = pd.DataFrame({"A__lag0": [1.0]})
        with self.assertRaises(ValueError):
            lag_coverage(frame, rows=[1])


if __name__ == "__main__":
    unittest.main()
