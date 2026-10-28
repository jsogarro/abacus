"""Tests for the Task 5.2.1 full-pool lagged feature table."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core.alignment import AlignmentPolicy
from abacus_core.benchmarks.features import (
    assemble_origin_safe_levels,
    build_pool_feature_table,
    fourier2,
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


class AssembleOriginSafeLevelsTests(unittest.TestCase):
    """D-044: each origin's row reflects only versions known as of that origin."""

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
            self._event("2000-01", 100.0, "2000-01-31", "v1"),
            self._event("2000-01", 101.0, "2000-05-15", "v2"),  # a later revision
            self._event("2000-02", 102.0, "2000-02-29", "v1"),
            self._event("2000-03", 103.0, "2000-03-31", "v1"),
            self._event("2000-04", 104.0, "2000-04-30", "v1"),
            self._event("2000-05", 105.0, "2000-05-31", "v1"),
            self._event("2000-06", 106.0, "2000-06-30", "v1"),
            # 2000-07 has no event at all: unpublished as of its own origin.
        ])

    def test_a_later_revision_does_not_move_an_earlier_origins_row(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-06-30", freq="ME")
        levels = assemble_origin_safe_levels(self.events, origins, {"S": self.policy})
        self.assertEqual(float(levels.loc[pd.Period("2000-01", "M"), "S"]), 100.0)
        self.assertEqual(float(levels.loc[pd.Period("2000-05", "M"), "S"]), 105.0)

    def test_an_origins_row_does_not_depend_on_how_far_the_call_extends(self) -> None:
        short = assemble_origin_safe_levels(
            self.events, pd.date_range("2000-01-31", "2000-03-31", freq="ME"), {"S": self.policy},
        )
        long = assemble_origin_safe_levels(
            self.events, pd.date_range("2000-01-31", "2000-06-30", freq="ME"), {"S": self.policy},
        )
        self.assertEqual(
            float(short.loc[pd.Period("2000-01", "M"), "S"]),
            float(long.loc[pd.Period("2000-01", "M"), "S"]),
        )

    def test_publication_lag_nan_is_preserved(self) -> None:
        origins = pd.date_range("2000-01-31", "2000-07-31", freq="ME")
        levels = assemble_origin_safe_levels(self.events, origins, {"S": self.policy})
        self.assertTrue(pd.isna(levels.loc[pd.Period("2000-07", "M"), "S"]))

    def test_a_downstream_lag_still_reads_the_pre_revision_value(self) -> None:
        """The leak a shared snapshot would cause: a later lag reading a revision early rows never saw."""
        origins = pd.date_range("2000-01-31", "2000-06-30", freq="ME")
        levels = assemble_origin_safe_levels(self.events, origins, {"S": self.policy})
        table = build_pool_feature_table(levels, ["S"], lags=2)
        self.assertEqual(float(table.loc[pd.Period("2000-02", "M"), "S__lag1"]), 100.0)


if __name__ == "__main__":
    unittest.main()
