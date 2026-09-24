"""Small real-data-shaped regressions for the embedded temporal contract."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / "abacus_temporal.py"


def events():
    return pd.DataFrame([
        ["x", "2020-01-01", "2020-01-31", "2020-02-10", 100., "a"],
        ["x", "2020-01-01", "2020-01-31", "2020-04-10", 150., "b"],
        ["x", "2020-02-01", "2020-02-29", "2020-03-15", 110., "c"],
    ], columns=["series", "period_start", "period_end", "known_at", "value", "version"])


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.exists(), "Temporal helper module has not been implemented")
        spec = importlib.util.spec_from_file_location("temporal_under_test", MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def test_asof_preserves_original_and_revision(self):
        early = self.m.events_asof(events(), "2020-03-01")
        self.assertEqual(early.value.tolist(), [100.])
        late = self.m.events_asof(events(), "2020-05-01")
        self.assertEqual(late.value.tolist(), [150., 110.])
        self.assertEqual(self.m.first_disclosed(events()).value.tolist(), [100., 110.])

    def test_histories_use_then_known_values_not_masked_final_values(self):
        history = self.m.history_asof(events(), ["2020-02-01", "2020-03-01", "2020-05-01"],
                                     ["2020-01-31", "2020-02-29"], "x")
        np.testing.assert_allclose(history, [[np.nan, np.nan], [100, np.nan], [150, 110]], equal_nan=True)

    def test_missing_availability_and_conflicting_versions_fail_closed(self):
        for column in ("known_at", "version", "period_start"):
            with self.assertRaises(ValueError):
                self.m.validate_events(events().drop(columns=column))
        broken = events()
        broken.loc[0, "known_at"] = None
        with self.assertRaises(ValueError):
            self.m.validate_events(broken)
        conflict = pd.concat([events(), events().iloc[:1].assign(value=999)])
        with self.assertRaises(ValueError):
            self.m.validate_events(conflict)

    def test_fiscal_selection_keeps_versions_and_exact_dates(self):
        raw = pd.DataFrame([
            ["firm", "2019-11-03", "2020-02-01", "2020-03-10", 100, "a", "old", "10-K"],
            ["firm", "2019-11-03", "2020-02-01", "2020-03-10", 101, "a", "new", "10-K"],
            ["firm", "2019-11-03", "2020-02-01", "2021-03-10", 120, "b", "new", "10-K"],
            ["firm", "2019-02-03", "2020-02-01", "2020-03-10", 400, "a", "new", "10-K"],
        ], columns=["series", "start", "end", "filed", "val", "accn", "tag", "form"])
        got = self.m.fiscal_revenue_events(raw, ["new", "old"])
        self.assertEqual(got.value.tolist(), [101, 120])
        self.assertEqual(got.period_end.dt.strftime("%Y-%m-%d").tolist(), ["2020-02-01"] * 2)
        self.assertEqual(got.version.tolist(), ["a", "b"])
        self.assertIn("tag", got.columns)
        self.assertEqual(got.known_at.iloc[0], pd.Timestamp("2020-03-11"))

    def test_empty_events_and_missing_filings(self):
        empty = events().iloc[:0]
        self.assertTrue(self.m.first_disclosed(empty).empty)
        self.assertTrue(self.m.events_asof(empty, "2021-01-01").empty)
        raw = pd.DataFrame([["firm", "2020-01-01", "2020-03-31", None, 100, "a", "rev", "10-Q"]],
                           columns=["series", "start", "end", "filed", "val", "accn", "tag", "form"])
        with self.assertRaises(ValueError):
            self.m.fiscal_revenue_events(raw, ["rev"])

    def test_off_calendar_forecast_origin_precedes_actual_period(self):
        frame = self.fiscal_events()
        frame.loc[1:, "period_start"] = "2020-10-25"
        frame.loc[1:, "period_end"] = "2021-01-30"
        idx = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        spec = self.m.revenue_targets(frame, idx, "firm")
        pos = np.flatnonzero(np.isfinite(spec["y"]))[0]
        self.assertEqual(idx[pos], pd.Timestamp("2020-09-30"))

    def fiscal_events(self):
        return pd.DataFrame([
            ["firm", "2019-11-03", "2020-02-01", "2020-03-10", 100, "a"],
            ["firm", "2020-11-01", "2021-01-30", "2021-03-15", 130, "b"],
            ["firm", "2020-11-01", "2021-01-30", "2022-03-15", 200, "c"],
        ], columns=events().columns)

    def test_revenue_target_is_single_forecast_origin_first_disclosed(self):
        index = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        spec = self.m.revenue_targets(self.fiscal_events(), index, "firm", lead=3)
        positions = np.flatnonzero(np.isfinite(spec["y"]))
        self.assertEqual(len(positions), 1)
        pos = positions[0]
        self.assertEqual(index[pos], pd.Timestamp("2020-10-31"))
        self.assertAlmostEqual(spec["y"][pos], .3)
        self.assertEqual(pd.Timestamp(spec["period_end"][pos]), pd.Timestamp("2021-01-30"))
        self.assertEqual(pd.Timestamp(spec["known_at"][pos]), pd.Timestamp("2021-03-15"))
        self.assertLess(index[pos], pd.Timestamp(spec["period_start"][pos]))

    def test_revenue_missing_year_does_not_interpolate(self):
        idx = pd.date_range("2020-01-31", periods=24, freq="ME")
        spec = self.m.revenue_targets(self.fiscal_events().iloc[1:], idx, "firm")
        self.assertFalse(np.isfinite(spec["y"]).any())

    def test_empty_origin_grid_returns_empty_target(self):
        spec = self.m.revenue_targets(self.fiscal_events(), pd.DatetimeIndex([]), "firm")
        self.assertEqual(len(spec["y"]), 0)

    def test_cache_rejects_missing_lead_and_infinite_labels(self):
        idx = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        spec = self.m.revenue_targets(self.fiscal_events(), idx, "firm")
        spec["node_idx"] = 0
        data = {"temporal_schema": self.m.TEMPORAL_SCHEMA, "monthly_index": idx,
                "time_index": idx, "node_names": ["firm"], "node_class": ["corp"],
                "X": np.zeros((len(idx), 1, 1)), "target_specs": {"revenue": spec},
                "feature_policy": "per_origin_asof"}
        del spec["lead"]
        with self.assertRaises(ValueError):
            self.m.validate_temporal_cache(data)
        spec["lead"] = 3
        spec["y"][0] = np.inf
        with self.assertRaises(ValueError):
            self.m.validate_temporal_cache(data)

    def test_fifty_three_week_year_and_delayed_denominator(self):
        frame = self.fiscal_events().iloc[:2].copy()
        frame.loc[1, "period_start"] = "2020-11-08"
        frame.loc[1, "period_end"] = "2021-02-06"
        frame.loc[0, "known_at"] = "2021-04-01"
        idx = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        spec = self.m.revenue_targets(frame, idx, "firm")
        pos = np.flatnonzero(np.isfinite(spec["y"]))[0]
        self.assertAlmostEqual(spec["y"][pos], .3)
        self.assertEqual(pd.Timestamp(spec["known_at"][pos]), pd.Timestamp("2021-04-01"))
        self.assertEqual(spec["history_events"].known_at.iloc[0], pd.Timestamp("2021-04-01"))

    def test_horizon_shifts_all_label_metadata_and_purges_late_filing(self):
        idx = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        base = self.m.revenue_targets(self.fiscal_events(), idx, "firm", lead=3)
        shifted = self.m.shift_target(base, 4)
        old = np.flatnonzero(np.isfinite(base["y"]))[0]
        new = np.flatnonzero(np.isfinite(shifted["y"]))[0]
        self.assertEqual(new, old - 3)
        self.assertEqual(shifted["lead"], 6)
        for key in ("period_start", "period_end", "known_at", "version"):
            self.assertEqual(shifted[key][new], base[key][old])
        self.assertEqual(self.m.available_labels(shifted, [new], "2021-03-14").tolist(), [])
        self.assertEqual(self.m.available_labels(shifted, [new], "2021-03-15").tolist(), [new])

    def test_safe_transforms_preserve_missing_and_handle_negative_values(self):
        rates = pd.Series([0., -1., 1., np.nan, 2.])
        np.testing.assert_allclose(self.m.typed_change(rates, "rate"),
                                   [np.nan, -1., 2., np.nan, np.nan], equal_nan=True)
        oil = pd.Series([10., 0., -37., 20.])
        np.testing.assert_allclose(self.m.typed_change(oil, "signed_price"),
                                   [np.nan, -10., -37., 57.], equal_nan=True)
        levels = pd.Series([100., np.nan, 110., 121.])
        np.testing.assert_allclose(self.m.typed_change(levels, "positive_level"),
                                   [np.nan, np.nan, np.nan, .1], equal_nan=True)
        with self.assertRaises(ValueError):
            self.m.typed_change(oil, "positive_level")
        with self.assertRaises(ValueError):
            self.m.typed_change(rates, "unknown")

    def test_cache_rejects_legacy_and_missing_metadata(self):
        with self.assertRaises(ValueError):
            self.m.validate_temporal_cache({"X": np.zeros((2, 1, 1)), "target_specs": {}})
        idx = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        spec = self.m.revenue_targets(self.fiscal_events(), idx, "firm")
        spec["node_idx"] = 0
        data = {"temporal_schema": self.m.TEMPORAL_SCHEMA, "monthly_index": idx,
                "time_index": idx, "node_names": ["firm"], "node_class": ["corp"],
                "X": np.zeros((len(idx), 1, 1)), "target_specs": {"revenue": spec},
                "feature_policy": "per_origin_asof"}
        self.m.validate_temporal_cache(data)
        del spec["known_at"]
        with self.assertRaises(ValueError):
            self.m.validate_temporal_cache(data)

    def test_cache_requires_forecast_mode_and_rejects_retrospective_origins(self):
        idx = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        spec = self.m.revenue_targets(self.fiscal_events(), idx, "firm")
        self.assertEqual(spec.get("target_mode"), "forecast")
        spec["node_idx"] = 0
        data = {"temporal_schema": self.m.TEMPORAL_SCHEMA, "monthly_index": idx,
                "time_index": idx, "node_names": ["firm"], "node_class": ["corp"],
                "X": np.zeros((len(idx), 1, 1)), "target_specs": {"revenue": spec},
                "feature_policy": "per_origin_asof"}
        del spec["target_mode"]
        with self.assertRaisesRegex(ValueError, "explicit forecast target_mode required"):
            self.m.validate_temporal_cache(data)
        spec["target_mode"] = "forecast"
        pos = np.flatnonzero(np.isfinite(spec["y"]))[0]
        original_start = spec["period_start"][pos]
        spec["period_start"][pos] = idx[pos].to_datetime64()
        with self.assertRaisesRegex(ValueError, "forecast origins must precede actual observation intervals"):
            self.m.validate_temporal_cache(data)
        spec["period_start"][pos] = original_start
        for key in self.m.LABEL_COLUMNS:
            spec[key][-1] = spec[key][pos]
        with self.assertRaisesRegex(ValueError, "forecast origins must precede actual observation intervals"):
            self.m.validate_temporal_cache(data)

    def test_typed_transforms_reject_nonfinite_inputs_and_overflow(self):
        for kind, values in (("rate", [0., np.inf]),
                             ("positive_level", [1e-308, 1e308]),
                             ("signed_price", [-1e308, 1e308])):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    self.m.typed_change(pd.Series(values), kind)


if __name__ == "__main__":
    unittest.main()
