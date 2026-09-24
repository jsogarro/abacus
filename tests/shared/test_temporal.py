"""Self-contained regressions for shared temporal rules and legacy representations."""
from copy import deepcopy
from datetime import date
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from abacus_core import temporal as t


def event_frame(rows):
    return pd.DataFrame(rows, columns=t.EVENT_COLUMNS)


def revisions():
    frame = event_frame([
        ["x", "2020-01-01", "2020-01-31", "2020-02-10", 100., "a"],
        ["x", "2020-01-01", "2020-01-31", "2020-04-10", 150., "b"],
        ["x", "2020-02-01", "2020-02-29", "2020-03-15", 110., "c"],
    ])
    frame.attrs["source"] = {"provider": "fixture", "adjustment": "SA"}
    return frame


def alfred_withdrawal_frame():
    from abacus_core.alfred import normalize_alfred_observations
    return normalize_alfred_observations(
        "X",
        [
            {"date": "2020-01-01", "realtime_start": "2020-02-10",
             "realtime_end": "2020-03-09", "value": 100},
            {"date": "2020-01-01", "realtime_start": "2020-03-10",
             "realtime_end": "2020-04-09", "value": "."},
            {"date": "2020-01-01", "realtime_start": "2020-04-10",
             "realtime_end": "9999-12-31", "value": 101},
        ],
        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")


def alfred_open_withdrawal_frame():
    from abacus_core.alfred import normalize_alfred_observations
    return normalize_alfred_observations(
        "X",
        [
            {"date": "2020-01-01", "realtime_start": "2020-02-10",
             "realtime_end": "2020-03-09", "value": 100},
            {"date": "2020-01-01", "realtime_start": "2020-03-10",
             "realtime_end": "9999-12-31", "value": None},
        ],
        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")


def alfred_missing_before_first_frame():
    from abacus_core.alfred import normalize_alfred_observations
    return normalize_alfred_observations(
        "X",
        [
            {"date": "2020-01-01", "realtime_start": "2020-02-01",
             "realtime_end": "2020-02-09", "value": "."},
            {"date": "2020-01-01", "realtime_start": "2020-02-10",
             "realtime_end": "9999-12-31", "value": 100},
        ],
        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")


def alfred_withdrawal_mid_history_frame():
    from abacus_core.alfred import normalize_alfred_observations
    return normalize_alfred_observations(
        "X",
        [
            {"date": "2020-01-01", "realtime_start": "2020-02-10",
             "realtime_end": "9999-12-31", "value": 100},
            {"date": "2020-02-01", "realtime_start": "2020-03-10",
             "realtime_end": "2020-04-09", "value": 110},
            {"date": "2020-02-01", "realtime_start": "2020-04-10",
             "realtime_end": "2020-05-09", "value": "."},
            {"date": "2020-02-01", "realtime_start": "2020-05-10",
             "realtime_end": "9999-12-31", "value": 111},
            {"date": "2020-03-01", "realtime_start": "2020-04-10",
             "realtime_end": "9999-12-31", "value": 120},
        ],
        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")


def alfred_latest_withdrawal_frame():
    from abacus_core.alfred import normalize_alfred_observations
    return normalize_alfred_observations(
        "X",
        [
            {"date": "2020-01-01", "realtime_start": "2020-02-10",
             "realtime_end": "9999-12-31", "value": 100},
            {"date": "2020-02-01", "realtime_start": "2020-03-10",
             "realtime_end": "2020-04-09", "value": 110},
            {"date": "2020-02-01", "realtime_start": "2020-04-10",
             "realtime_end": "9999-12-31", "value": "."},
        ],
        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")


def alfred_malformed_sidecar_frame():
    frame = alfred_withdrawal_frame()
    frame.attrs[t.TEMPORAL_SIDECAR_ATTR].payload["raw_missing_observations"] = [{"series": "X"}]
    return frame


def fiscal_frame():
    return event_frame([
        ["firm", "2019-11-03", "2020-02-01", "2021-04-01", 100, "base"],
        ["firm", "2019-11-03", "2020-02-01", "2021-05-01", 200, "base-revised"],
        ["firm", "2020-11-08", "2021-02-06", "2021-03-15", 130, "initial"],
        ["firm", "2020-11-08", "2021-02-06", "2022-03-15", 260, "revised"],
    ])


def monthly_frame():
    ends = pd.date_range("2020-01-31", periods=27, freq="ME")
    rows = []
    for i, end in enumerate(ends):
        rows.append(["x", end.replace(day=1), end, end + pd.Timedelta(days=10),
                     100. + i, f"initial-{i}"])
    rows.append(["x", ends[0].replace(day=1), ends[0], pd.Timestamp("2021-06-10"), 200., "revision-0"])
    rows.append(["x", ends[12].replace(day=1), ends[12], pd.Timestamp("2022-06-10"), 224., "revision-12"])
    return event_frame(rows)


def cache_fixture():
    index = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
    spec = t.revenue_targets(fiscal_frame(), index, "firm")
    spec["node_idx"] = np.int64(0)
    return {"temporal_schema": t.TEMPORAL_SCHEMA, "feature_policy": "per_origin_asof",
            "monthly_index": index, "time_index": index.copy(),
            "X": np.zeros((len(index), 1, 7), dtype=np.float32),
            "node_names": ["firm"], "node_class": ["corp"], "target_specs": {"revenue": spec}}


class EventTests(unittest.TestCase):
    def test_validation_retains_metadata_extra_columns_dtypes_and_input(self):
        original = revisions().assign(note=["first", "revised", "second"])
        duplicate = pd.concat([original, original.iloc[:1]], ignore_index=True)
        duplicate.attrs = deepcopy(original.attrs)
        before = deepcopy(duplicate)
        got = t.validate_events(duplicate)
        assert_frame_equal(duplicate, before)
        self.assertEqual(got.note.tolist(), ["first", "revised", "second"])
        self.assertEqual(got.attrs, original.attrs)
        self.assertEqual(got.value.dtype, np.dtype("float64"))
        self.assertEqual(got.known_at.dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(got.version.dtype, np.dtype("object"))
        got.loc[0, "value"] = -1
        self.assertEqual(original.value.iloc[0], 100)

    def test_legacy_identifiers_values_and_timezones_are_coerced(self):
        for value, dtype in [(True, "bool"), ("1.25", "float64"), ("2", "int64")]:
            with self.subTest(value=value):
                frame = event_frame([[7, "2020-01-01T00:00:00-05:00", "2020-01-31T00:00:00-05:00",
                                      "2020-02-01T00:00:00-05:00", value, False]])
                got = t.validate_events(frame)
                self.assertEqual(got.series.iloc[0], "7")
                self.assertEqual(got.version.iloc[0], "False")
                self.assertEqual(got.value.dtype, np.dtype(dtype))
                self.assertEqual(got.known_at.iloc[0], pd.Timestamp("2020-02-01T05:00:00"))

    def test_empty_and_nullable_frames_keep_their_numeric_dtype(self):
        frame = revisions()
        frame["value"] = pd.array([100, 150, 110], dtype="Int64")
        self.assertEqual(str(t.validate_events(frame).value.dtype), "Int64")
        assert_frame_equal(t.validate_events(frame.iloc[:0]), t.events_asof(frame.iloc[:0], "2021-01-01"))

    def test_invalid_events_retain_specific_errors(self):
        cases = [("series", " ", "Empty series"), ("version", "", "Empty version"),
                 ("known_at", None, "must be present"), ("value", np.nan, "must be present"),
                 ("value", np.inf, "must be finite"),
                 ("period_start", "2020-02-01", "period start must not follow period end")]
        for field, value, message in cases:
            with self.subTest(field=field, value=value):
                frame = revisions()
                frame.loc[0, field] = value
                before = deepcopy(frame)
                with self.assertRaisesRegex(ValueError, message):
                    t.validate_events(frame)
                assert_frame_equal(frame, before)
        for field in t.EVENT_COLUMNS:
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, "Missing event fields"):
                t.validate_events(revisions().drop(columns=field))

    def test_release_clock_may_precede_period_end_but_consumers_wait_for_completion(self):
        frame = event_frame([[
            "MICH", "1999-02-01", "1999-02-28", "1999-02-27", 4.2, "1999-02-26"
        ]])
        validated = t.validate_events(frame)
        self.assertEqual(validated.known_at.iloc[0], pd.Timestamp("1999-02-27"))
        stateful = t.validate_tombstone_events(frame.assign(state="finite"))
        self.assertEqual(stateful.state.tolist(), ["finite"])
        self.assertEqual(t.events_asof(frame, "1999-02-27").value.tolist(), [4.2])

        history = t.history_asof(frame, ["1999-02-27", "1999-02-28"],
                                 ["1999-02-28"], "MICH")
        np.testing.assert_allclose(history, [[np.nan], [4.2]], equal_nan=True)

        feature_frame = pd.concat([
            event_frame([["MICH", "1999-01-01", "1999-01-31", "1999-01-31", 5.0, "1999-01-31"]]),
            frame,
        ], ignore_index=True)
        features = t.causal_node_features(
            feature_frame, ["1999-02-27", "1999-02-28"], ["MICH"], {"MICH": "rate"}, {"MICH": "M"})
        np.testing.assert_allclose(features[:, 0, 0], [5.0, 4.2])

        spec = {"y": np.array([1.0]), "known_at": ["1999-02-27"],
                "period_end": ["1999-02-28"]}
        self.assertEqual(t.available_labels(spec, [0], "1999-02-27").tolist(), [])
        self.assertEqual(t.available_labels(spec, [0], "1999-02-28").tolist(), [0])

    def test_strict_finite_validator_rejects_missing_until_state_view(self):
        masked = event_frame([[
            "x", "2020-01-01", "2020-01-31", "2020-03-11", np.nan, "withdrawal"
        ]])
        with self.assertRaisesRegex(ValueError, "must be present"):
            t.validate_events(masked)
        with self.assertRaisesRegex(ValueError, "Missing tombstone event fields"):
            t.validate_tombstone_events(masked)
        stateful = masked.assign(state="withdrawn")
        accepted = t.validate_tombstone_events(stateful)
        self.assertEqual(accepted.state.tolist(), ["withdrawn"])
        self.assertTrue(pd.isna(accepted.value.iloc[0]))
        selected = t.events_asof_state(stateful, "2020-03-11")
        self.assertEqual(selected.state.tolist(), ["withdrawn"])
        self.assertTrue(pd.isna(selected.value.iloc[0]))
        self.assertEqual(t.events_with_state(stateful).state.tolist(), ["withdrawn"])
        for state in ("finite", "missing"):
            invalid = masked.assign(state=state, value=1.0 if state == "missing" else np.nan)
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "require"):
                t.validate_tombstone_events(invalid)
        with self.assertRaisesRegex(ValueError, "numeric or masked"):
            t.validate_tombstone_events(masked.assign(state="withdrawn", value=""))

    def test_ambiguous_values_and_reused_versions_are_rejected(self):
        conflicting = pd.concat([revisions(), revisions().iloc[:1].assign(value=999)])
        with self.assertRaisesRegex(ValueError, "Conflicting values"):
            t.validate_events(conflicting)
        reused = revisions()
        reused.loc[1, "version"] = "a"
        with self.assertRaisesRegex(ValueError, "A version cannot change"):
            t.validate_events(reused)

    def test_asof_cutoff_inclusive_and_first_truth_are_distinct(self):
        frame = revisions()
        before = deepcopy(frame)
        self.assertTrue(t.events_asof(frame, "2020-02-09").empty)
        self.assertEqual(t.events_asof(frame, "2020-02-09T19:00:00-05:00").value.tolist(), [100])
        self.assertEqual(t.events_asof(frame, "2020-05-01").value.tolist(), [150, 110])
        self.assertEqual(t.events_asof(frame, "2020-05-01", first=True).value.tolist(), [100, 110])
        self.assertEqual(t.first_disclosed(frame).value.tolist(), [100, 110])
        assert_frame_equal(frame, before)

    def test_alfred_sidecar_drives_direct_asof_history_and_features(self):
        frame = alfred_withdrawal_frame()
        self.assertEqual(frame.attrs[t.TEMPORAL_SIDECAR_ATTR].payload["period_policies"], {"X": "calendar_month"})
        self.assertEqual(t.events_asof(frame, "2020-03-10").value.tolist(), [100.])
        self.assertTrue(t.events_asof(frame, "2020-03-11").empty)
        masked = t.events_asof_state(frame, "2020-03-11")
        self.assertEqual(masked.state.tolist(), ["withdrawn"])
        self.assertTrue(pd.isna(masked.value.iloc[0]))
        self.assertEqual(masked.version.tolist(), ["2020-03-10"])
        self.assertEqual(masked.known_at.tolist(), [pd.Timestamp("2020-03-11")])
        state_history = t.events_with_state(frame)
        self.assertEqual(state_history[["version", "known_at", "state"]].to_dict("records"), [
            {"version": "2020-02-10", "known_at": pd.Timestamp("2020-02-11"),
             "state": "finite"},
            {"version": "2020-03-10", "known_at": pd.Timestamp("2020-03-11"),
             "state": "withdrawn"},
            {"version": "2020-04-10", "known_at": pd.Timestamp("2020-04-11"),
             "state": "finite"},
        ])
        self.assertEqual(state_history.loc[state_history.state == "withdrawn",
                         "raw_realtime_end"].tolist(), ["2020-04-09"])
        self.assertTrue(t.events_asof(frame, "2020-04-10").empty)
        self.assertEqual(t.events_asof(frame, "2020-04-11").value.tolist(), [101.])
        self.assertEqual(t.events_asof(frame, "2020-04-11", first=True).value.tolist(), [100.])
        self.assertEqual(t.first_disclosed(frame).value.tolist(), [100.])
        history = t.history_asof(frame, ["2020-03-11", "2020-04-11"], ["2020-01-31"], "X")
        np.testing.assert_allclose(history, [[np.nan], [101.]], equal_nan=True)
        features = t.causal_node_features(
            frame, ["2020-03-11", "2020-04-11"], ["X"], {"X": "positive_level"}, {"X": "M"})
        np.testing.assert_array_equal(features[:, 0, 0], [0., 101.])
        self.assertEqual(features[0, 0, 4], 1.)

    def test_explicit_missing_state_is_preserved_instead_of_reclassified(self):
        from abacus_core import alfred
        frame = alfred_withdrawal_frame()
        raw = deepcopy(frame.attrs["raw_missing_observations"])
        rich = deepcopy(frame.attrs["tombstone_observations"])
        rich[0]["state"] = "missing"
        attached = alfred.attach_alfred_temporal_sidecar(
            frame, raw, {"X": "calendar_month"}, tombstone_observations=rich)
        state = t.events_asof_state(attached, "2020-03-11")
        self.assertEqual(state.state.tolist(), ["missing"])

    def test_state_view_scopes_a_panel_sidecar_to_the_selected_series(self):
        from abacus_core import alfred
        frame_x = alfred_latest_withdrawal_frame()
        frame_y = alfred.normalize_alfred_observations(
            "Y", [
                {"date": "2020-01-01", "realtime_start": "2020-02-10",
                 "realtime_end": "9999-12-31", "value": 200},
                {"date": "2020-02-01", "realtime_start": "2020-03-10",
                 "realtime_end": "2020-04-09", "value": 210},
                {"date": "2020-02-01", "realtime_start": "2020-04-10",
                 "realtime_end": "9999-12-31", "value": "."},
            ], native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")
        combined = pd.concat([frame_x, frame_y], ignore_index=True)
        raw = frame_x.attrs["raw_missing_observations"] + frame_y.attrs["raw_missing_observations"]
        rich = frame_x.attrs["tombstone_observations"] + frame_y.attrs["tombstone_observations"]
        attached = alfred.attach_alfred_temporal_sidecar(
            combined, raw, {"X": "calendar_month", "Y": "calendar_month"},
            tombstone_observations=rich)
        sidecar = attached.attrs[t.TEMPORAL_SIDECAR_ATTR]
        selected = t.events_asof_state(
            attached.loc[attached.series == "X"], "2020-04-11", sidecar=sidecar)
        self.assertEqual(selected.series.tolist(), ["X", "X"])
        self.assertEqual(selected.state.tolist(), ["finite", "withdrawn"])

    def test_alfred_open_withdrawal_and_missing_before_first_keep_their_distinct_rules(self):
        terminal = alfred_open_withdrawal_frame()
        self.assertEqual(t.events_asof(terminal, "2020-03-10").value.tolist(), [100.])
        self.assertTrue(t.events_asof(terminal, "2020-03-11").empty)
        terminal_state = t.events_asof(terminal, "2020-03-11", include_tombstones=True)
        self.assertEqual(terminal_state.state.tolist(), ["withdrawn"])
        self.assertTrue(pd.isna(terminal_state.value.iloc[0]))
        terminal_history = t.events_with_state(terminal)
        self.assertEqual(terminal_history[["version", "known_at", "state"]].to_dict("records"), [
            {"version": "2020-02-10", "known_at": pd.Timestamp("2020-02-11"),
             "state": "finite"},
            {"version": "2020-03-10", "known_at": pd.Timestamp("2020-03-11"),
             "state": "withdrawn"},
        ])
        self.assertEqual(terminal_history.loc[terminal_history.state == "withdrawn",
                         "raw_realtime_end"].tolist(), ["9999-12-31"])
        self.assertTrue(t.events_asof(terminal, "2030-01-01").empty)
        before_first = alfred_missing_before_first_frame()
        self.assertTrue(t.events_asof(before_first, "2020-02-10").empty)
        missing_state = t.events_asof_state(before_first, "2020-02-10")
        self.assertEqual(missing_state.state.tolist(), ["missing"])
        self.assertTrue(pd.isna(missing_state.value.iloc[0]))
        missing_history = t.events_with_state(before_first)
        self.assertEqual(missing_history[["version", "known_at", "state"]].to_dict("records"), [
            {"version": "2020-02-01", "known_at": pd.Timestamp("2020-02-02"),
             "state": "missing"},
            {"version": "2020-02-10", "known_at": pd.Timestamp("2020-02-11"),
             "state": "finite"},
        ])
        self.assertEqual(t.events_asof(before_first, "2020-02-11").value.tolist(), [100.])
        self.assertEqual(t.first_disclosed(before_first).value.tolist(), [100.])

    def test_alfred_mid_history_mask_does_not_carry_an_older_value(self):
        frame = alfred_withdrawal_mid_history_frame()
        state = t.events_asof_state(frame, "2020-04-11")
        by_end = state.set_index("period_end")
        self.assertEqual(by_end.loc[pd.Timestamp("2020-01-31"), "value"], 100.)
        self.assertEqual(by_end.loc[pd.Timestamp("2020-03-31"), "value"], 120.)
        self.assertEqual(by_end.loc[pd.Timestamp("2020-02-29"), "state"], "withdrawn")
        self.assertTrue(pd.isna(by_end.loc[pd.Timestamp("2020-02-29"), "value"]))
        self.assertEqual(by_end.loc[pd.Timestamp("2020-02-29"), "known_at"],
                         pd.Timestamp("2020-04-11"))
        history = t.history_asof(
            frame, ["2020-04-11"], ["2020-01-31", "2020-02-29", "2020-03-31"], "X")
        np.testing.assert_allclose(history, [[100., np.nan, 120.]], equal_nan=True)
        reposted = t.events_asof_state(frame, "2020-05-11")
        self.assertEqual(reposted.loc[reposted.period_end == pd.Timestamp("2020-02-29"),
                                      "value"].tolist(), [111.])

    def test_features_do_not_use_an_older_period_after_latest_withdrawal(self):
        frame = alfred_latest_withdrawal_frame()
        features = t.causal_node_features(
            frame, ["2020-04-11"], ["X"], {"X": "positive_level"}, {"X": "M"})
        np.testing.assert_array_equal(features[0, 0, :5], [0., 0., 0., 0., 1.])

    def test_malformed_temporal_sidecar_is_rejected(self):
        frame = revisions()
        frame.attrs[t.TEMPORAL_SIDECAR_ATTR] = {"payload": {"unexpected": True}}
        with self.assertRaisesRegex(ValueError, "Temporal sidecar is malformed"):
            t.events_asof(frame, "2020-05-01")
        with self.assertRaisesRegex(ValueError, "sidecar is malformed"):
            t.events_asof(alfred_malformed_sidecar_frame(), "2020-05-01")

    def test_generic_sidecar_is_typed_detached_and_json_safe(self):
        sidecar = t.CallableTemporalSidecar(
            {"take": 1}, lambda frame, payload, origin, first: frame.iloc[:payload["take"]])
        attached = t.attach_temporal_sidecar(revisions(), sidecar)
        self.assertEqual(t.events_asof(attached, "2020-05-01").value.tolist(), [150.])
        self.assertEqual(t.events_asof(attached, "2020-05-01", first=True).value.tolist(), [100, 110])
        self.assertEqual(json.loads(json.dumps(attached.attrs))[t.TEMPORAL_SIDECAR_ATTR],
                         {"payload": {"take": 1}})

    def test_history_uses_observation_periods_revisions_and_missing(self):
        origins = ["2020-02-01", "2020-03-01", "2020-05-01"]
        periods = ["2020-01-31", "2020-02-29", "2020-03-31"]
        expected = [[np.nan, np.nan, np.nan], [100, np.nan, np.nan], [150, 110, np.nan]]
        for representation in (periods, tuple(periods), pd.Series(periods), pd.DatetimeIndex(periods),
                               np.asarray(periods), np.asarray(periods, dtype="datetime64[ns]")):
            with self.subTest(representation=type(representation)):
                got = t.history_asof(revisions(), origins, representation, "x")
                np.testing.assert_allclose(got, expected, equal_nan=True)
                self.assertEqual(got.dtype, np.dtype("float64"))
        self.assertTrue(np.isnan(t.history_asof(revisions(), origins, periods, "absent")).all())

    def test_history_rejects_distinct_intervals_sharing_one_end(self):
        frame = pd.concat([revisions(), revisions().iloc[:1].assign(period_start="2020-01-02")])
        with self.assertRaisesRegex(ValueError, "Ambiguous intervals share a period end"):
            t.history_asof(frame, ["2020-03-01"], ["2020-01-31"], "x")

    def test_history_accepts_pandas_component_dates(self):
        parts = {"year": [2020, 2020, 2020], "month": [1, 2, 3], "day": [31, 29, 31]}
        for periods in (pd.DataFrame(parts), parts):
            got = t.history_asof(revisions(), ["2020-05-01"], periods, "x")
            np.testing.assert_allclose(got, [[150, 110, np.nan]], equal_nan=True)


class FiscalTests(unittest.TestCase):
    def test_filing_selection_preserves_priority_versions_dates_and_extra_fields(self):
        raw = pd.DataFrame([
            ["firm", "2019-11-03", "2020-02-01", "2020-03-10", 100, "a", "old", "10-K"],
            ["firm", "2019-11-03", "2020-02-01", "2020-03-10", 101, "a", "new", "10-K"],
            ["firm", "2019-11-03", "2020-02-01", "2021-03-10", 120, "b", "old", "10-K/A"],
            ["firm", "2019-02-03", "2020-02-01", "2020-03-10", 400, "a", "new", "10-K"],
            ["firm", "2020-02-02", "2020-05-02", "2020-06-01", 150, "c", "new", "8-K"],
        ], columns=["series", "start", "end", "filed", "val", "accn", "tag", "form"])
        before = deepcopy(raw)
        got = t.fiscal_revenue_events(raw, ("new", "old"))
        self.assertEqual(got.value.tolist(), [101, 120])
        self.assertEqual(got.version.tolist(), ["a", "b"])
        self.assertEqual(got.tag.tolist(), ["new", "old"])
        self.assertEqual(got.period_end.tolist(), [pd.Timestamp("2020-02-01")] * 2)
        self.assertEqual(got.known_at.iloc[0], pd.Timestamp("2020-03-11"))
        self.assertNotIn("_tag_rank", got)
        assert_frame_equal(raw, before)
        self.assertTrue(t.fiscal_revenue_events(raw, []).empty)
        with self.assertRaisesRegex(ValueError, "Missing SEC fields"):
            t.fiscal_revenue_events(raw.drop(columns="accn"), ["new"])
        raw.loc[1, "filed"] = None
        with self.assertRaisesRegex(ValueError, "actual filing dates"):
            t.fiscal_revenue_events(raw, ["new"])

    def test_sparse_fifty_three_week_target_keeps_initial_denominator_vintage(self):
        index = pd.date_range("2019-01-31", "2022-12-31", freq="ME")
        frame = fiscal_frame()
        before = deepcopy(frame)
        got = t.revenue_targets(frame, index, "firm", np.int64(3))
        positions = np.flatnonzero(np.isfinite(got["y"]))
        self.assertEqual(len(positions), 1)
        p = positions[0]
        self.assertEqual(index[p], pd.Timestamp("2020-10-31"))
        self.assertAlmostEqual(got["y"][p], .3)
        self.assertEqual(got["known_at"][p], np.datetime64("2021-04-01"))
        self.assertEqual(got["version"][p], "initial|base")
        self.assertEqual(got["lead"], 3)
        self.assertEqual(got["target_mode"], "forecast")
        self.assertEqual(got["history_events"].period_end.iloc[0], pd.Timestamp("2021-02-06"))
        assert_frame_equal(frame, before)

    def test_calendar_range_missing_and_nonpositive_denominators_stay_sparse(self):
        index = pd.date_range("2020-01-31", "2020-12-31", freq="ME")
        self.assertFalse(np.isfinite(t.revenue_targets(fiscal_frame(), index, "firm")["y"]).any())
        empty = t.revenue_targets(fiscal_frame(), [], "firm")
        self.assertEqual(empty["y"].shape, (0,))
        for frame in [fiscal_frame().iloc[2:], fiscal_frame().assign(value=0), fiscal_frame().assign(series="other")]:
            self.assertFalse(np.isfinite(t.revenue_targets(frame, index, "firm")["y"]).any())
        late = pd.date_range("2021-12-31", periods=12, freq="ME")
        self.assertFalse(np.isfinite(t.revenue_targets(fiscal_frame(), late, "firm")["y"]).any())

    def test_invalid_origins_and_ambiguous_year_ago_matches_fail(self):
        for index in [["2021-01-31", "2020-12-31"], ["2020-12-31", "2020-12-31"]]:
            with self.assertRaisesRegex(ValueError, "unique and increasing"):
                t.revenue_targets(fiscal_frame(), index, "firm")
        extra = fiscal_frame().iloc[:1].assign(period_start="2019-11-10", period_end="2020-02-08")
        frame = pd.concat([fiscal_frame(), extra])
        with self.assertRaisesRegex(ValueError, "Ambiguous fiscal year-ago interval"):
            t.revenue_targets(frame, pd.date_range("2019-01-31", "2022-12-31", freq="ME"), "firm")

    def test_two_fiscal_targets_cannot_share_one_forecast_origin(self):
        frame = event_frame([
            ["firm", "2019-10-01", "2019-12-01", "2020-01-01", 100, "a"],
            ["firm", "2019-10-29", "2019-12-29", "2020-02-01", 200, "b"],
            ["firm", "2020-10-01", "2020-12-01", "2021-01-01", 120, "c"],
            ["firm", "2020-10-29", "2020-12-29", "2021-02-01", 250, "d"],
        ])
        with self.assertRaisesRegex(ValueError, "Multiple fiscal targets map to one origin"):
            t.revenue_targets(frame, pd.date_range("2019-01-31", "2022-12-31", freq="ME"), "firm")


class TargetTests(unittest.TestCase):
    def test_monthly_yoy_is_horizon_one_with_separate_initial_truth(self):
        index = pd.date_range("2019-12-31", "2022-12-31", freq="ME")
        frame = monthly_frame()
        frame.loc[0, "known_at"] = pd.Timestamp("2021-04-01")
        before = deepcopy(frame)
        got = t.monthly_targets(frame, index, "x")
        p = index.get_loc("2020-12-31")
        self.assertAlmostEqual(got["y"][p], .12)
        self.assertEqual(got["known_at"][p], np.datetime64("2021-04-01"))
        self.assertEqual(got["version"][p], "initial-12|initial-0")
        self.assertEqual((got["lead"], got["frequency"], got["units"]), (1, "monthly", "fraction"))
        rate = t.monthly_targets(frame, index, "x", "rate")
        self.assertEqual(rate["y"][p], 12)
        self.assertEqual(rate["units"], "percentage_points")
        missing = frame.loc[frame.period_end != pd.Timestamp("2020-01-31")]
        self.assertTrue(np.isnan(t.monthly_targets(missing, index, "x")["y"][p]))
        assert_frame_equal(frame, before)

    def test_history_target_preserves_full_history_but_assigns_first_release(self):
        frame = revisions()
        index = pd.date_range("2019-12-31", "2020-06-30", freq="ME")
        spec = t.target_from_history(frame, index, "x", np.int32(2), "monthly", "units")
        self.assertEqual(spec["y"][:2].tolist(), [100, 110])
        self.assertEqual(len(spec["history_events"]), 3)
        self.assertEqual(spec["version"][:2].tolist(), ["a", "c"])
        self.assertEqual(spec["lead"], 2)
        for key in ("period_start", "period_end", "known_at"):
            self.assertEqual(spec[key].dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(spec["version"].dtype, np.dtype("object"))
        for origins in ([], ["2021-01-31"], ["2019-12-31"]):
            result = t.target_from_history(frame, origins, "x", 1, "monthly")
            self.assertFalse(np.isfinite(result["y"]).any())

    def test_history_target_rejects_origin_collision(self):
        frame = pd.concat([revisions(), revisions().iloc[:1].assign(period_start="2020-01-15")])
        with self.assertRaisesRegex(ValueError, "Multiple targets at one forecast origin"):
            t.target_from_history(frame, pd.date_range("2019-12-31", periods=5, freq="ME"), "x", 1, "monthly")

    def test_shift_preserves_dtype_metadata_and_shallow_history_alias(self):
        spec = t.target_from_history(revisions(), pd.date_range("2019-12-31", periods=5, freq="ME"), "x", 1, "monthly")
        spec["custom"] = {"label": "kept"}
        before = deepcopy(spec)
        for horizon in (True, np.int32(2), 100):
            got = t.shift_target(spec, horizon)
            self.assertIs(got["history_events"], spec["history_events"])
            self.assertIs(got["custom"], spec["custom"])
            offset = int(horizon) - 1
            for key in t.LABEL_COLUMNS:
                self.assertEqual(got[key].dtype, spec[key].dtype)
                self.assertFalse(np.shares_memory(got[key], spec[key]))
                np.testing.assert_array_equal(got[key][:max(0, len(got[key]) - offset)], spec[key][offset:])
                np.testing.assert_array_equal(spec[key], before[key])
            self.assertEqual(got["lead"], int(horizon))
        self.assertTrue(np.isnan(t.shift_target(spec, 100)["y"]).all())
        for bad in (0, -1, 1.5, "2"):
            with self.assertRaisesRegex(ValueError, "Horizon must be a positive integer"):
                t.shift_target(spec, bad)
        for key in t.LABEL_COLUMNS:
            bad = deepcopy(spec)
            del bad[key]
            with self.assertRaisesRegex(ValueError, f"Missing label metadata: {key}"):
                t.shift_target(bad, 1)

    def test_shift_accepts_legacy_lists_and_dictionary_subclasses(self):
        class LegacySpec(dict):
            pass
        spec = LegacySpec(y=[1., 2.], period_start=["2021-01-01", "2021-02-01"],
                          period_end=["2021-01-31", "2021-02-28"], known_at=["2021-02-01", "2021-03-01"],
                          version=[1, 2], lead="1")
        got = t.shift_target(spec, 2)
        self.assertIs(type(got), dict)
        self.assertEqual(got["y"].tolist()[0], 2)
        self.assertEqual(got["period_start"].dtype, np.dtype("<U10"))
        self.assertEqual(got["version"].tolist(), [2, None])

    def test_available_labels_cutoff_and_missing_metadata(self):
        spec = {"y": [1., np.nan, 3., 4.], "known_at": ["2021-01-01", "2021-01-01", None, "2021-01-03"]}
        got = t.available_labels(spec, [0., 1., 2., 3.], "2021-01-02T19:00:00-05:00")
        self.assertEqual(got.tolist(), [0, 3])
        self.assertEqual(got.dtype, np.dtype(int))
        with self.assertRaisesRegex(ValueError, "Target availability metadata is required"):
            t.available_labels({"y": [1]}, [0], "2021-01-01")

    def test_aux_uses_available_initial_values_without_padding(self):
        spec = t.target_from_history(revisions(), pd.date_range("2019-12-31", periods=5, freq="ME"), "x", 1, "monthly")
        np.testing.assert_array_equal(t.target_aux(spec, "2020-05-01", 2, 2), [105, 110, 100])
        self.assertEqual(t.target_aux(spec, "2020-05-01", 2, 2).dtype, np.dtype("float32"))
        self.assertEqual(t.disclosed_history(spec, "2020-05-01").value.tolist(), [100, 110])
        with self.assertRaisesRegex(ValueError, "No disclosed target history"):
            t.target_aux(spec, "2020-02-01", 2, 1)
        with self.assertRaisesRegex(ValueError, "Insufficient disclosed target lags"):
            t.target_aux(spec, "2020-03-01", 2, 2)

    def test_fit_positions_forecast_ids_and_gap_safe_mase_history(self):
        index = pd.date_range("2019-12-31", "2022-12-31", freq="ME")
        spec = t.monthly_targets(monthly_frame(), index, "x")
        data = {"time_index": index}
        fold = {"train": (0, 18), "val": (18, 24), "test": (24, 30)}
        train = t.fit_positions(data, fold, spec, "train", 2)
        np.testing.assert_array_equal(train, np.arange(12, 17))
        np.testing.assert_array_equal(t.fit_positions(data, fold, spec, "val", 2), np.arange(18, 23))
        np.testing.assert_array_equal(t.fit_positions(data, fold, spec, "test", 2), np.arange(24, 27))
        ids = t.forecast_ids(data, spec, [12])
        self.assertEqual(ids, [(str(index[12]), str(spec["period_start"][12]), str(spec["period_end"][12]))])
        default = t.fit_mase_history(data, fold, spec, 2)
        np.testing.assert_array_equal(default["values"], spec["y"][train])
        got = t.fit_mase_history(data, fold, spec, 2, positions=[12, 14])
        np.testing.assert_array_equal(got["period_end"], spec["period_end"][[12, 14]])
        self.assertEqual(got["frequency"], "monthly")
        del spec["frequency"]
        self.assertEqual(t.fit_mase_history(data, fold, spec, 2)["frequency"], "fiscal_quarter")


class TransformTests(unittest.TestCase):
    def test_native_units_positive_levels_missing_values_and_series_metadata(self):
        values = pd.Series([100., 110., np.nan, 121.], index=list("abcd"), name="level")
        before = values.copy()
        got = t.typed_change(values, "positive_level")
        assert_series_equal(got, pd.Series([np.nan, .1, np.nan, np.nan], index=list("abcd"), name="level"))
        assert_series_equal(values, before)
        for kind in ("rate", "spread", "signed_price"):
            np.testing.assert_allclose(t.typed_change([10., 0., -37., 20.], kind), [np.nan, -10., -37., 57.], equal_nan=True)
        np.testing.assert_allclose(t.typed_change(["1", "2", "4"], "rate", 2), [np.nan, np.nan, 3.], equal_nan=True)
        np.testing.assert_allclose(t.typed_change([True, False], "rate"), [np.nan, -1], equal_nan=True)

    def test_bad_kinds_periods_nonpositive_and_overflow_are_rejected(self):
        for values, kind, periods, message in [([1, 2], "rate", 0, "periods must be positive"),
                ([1, 2], "unknown", 1, "Unknown transform kind"),
                ([1, 0], "positive_level", 1, "nonpositive value"),
                ([0, np.inf], "rate", 1, "finite or missing"),
                ([1e-308, 1e308], "positive_level", 1, "overflow"),
                ([-1e308, 1e308], "signed_price", 1, "overflow")]:
            with self.subTest(kind=kind, values=values), self.assertRaisesRegex(ValueError, message):
                t.typed_change(values, kind, periods)


class CacheTests(unittest.TestCase):
    def test_legacy_boolean_node_indices_preserve_container_dispatch(self):
        # These outcomes preserve the legacy validator, not cache qualification.
        mismatch = "explicit series must match target node"
        invalid = "explicit valid node_idx required"
        ambiguous = "truth value of an array with more than one element is ambiguous"
        cases = [
            (["firm"], False, "firm", None),
            (["firm"], False, "OTHER", mismatch),
            (["firm"], True, "firm", invalid),
            (["firm"], True, "OTHER", invalid),
            (["firm", "second"], False, "firm", None),
            (["firm", "second"], False, "OTHER", mismatch),
            (["firm", "second"], True, "second", None),
            (["firm", "second"], True, "OTHER", mismatch),
            (np.asarray(["firm"]), False, "firm", None),
            (np.asarray(["firm"]), False, "OTHER", None),
            (np.asarray(["firm"]), True, "firm", invalid),
            (np.asarray(["firm"]), True, "OTHER", invalid),
            (np.asarray(["firm", "second"]), False, "firm", None),
            (np.asarray(["firm", "second"]), False, "OTHER", None),
            (np.asarray(["firm", "second"]), True, "second", ambiguous),
            (np.asarray(["firm", "second"]), True, "OTHER", ambiguous),
        ]
        for names, node, series, error in cases:
            data = cache_fixture()
            data["node_names"] = names
            data["node_class"] = ["corp"] * len(names)
            data["X"] = np.repeat(data["X"], len(names), axis=1)
            spec = data["target_specs"]["revenue"]
            spec["node_idx"], spec["series"] = node, series
            before = deepcopy(data)
            with self.subTest(container=type(names).__name__, size=len(names), node=node, series=series):
                # NumPy 2.0 warns when the legacy False selection is truth-tested.
                with warnings.catch_warnings(record=True):
                    if error is None:
                        t.validate_temporal_cache(data)
                    else:
                        with self.assertRaisesRegex(ValueError, error):
                            t.validate_temporal_cache(data)
                self.assertIs(spec["node_idx"], node)
                np.testing.assert_array_equal(data["node_names"], before["node_names"])
                np.testing.assert_array_equal(data["X"], before["X"])
                for key in t.LABEL_COLUMNS:
                    np.testing.assert_array_equal(spec[key], before["target_specs"]["revenue"][key])
                assert_frame_equal(spec["history_events"], before["target_specs"]["revenue"]["history_events"])

    def test_numpy_boolean_scalars_retain_legacy_node_rejection(self):
        for names in (["firm", "second"], np.asarray(["firm", "second"])):
            for node in (np.bool_(False), np.bool_(True)):
                data = cache_fixture()
                data["node_names"] = names
                data["node_class"] = ["corp", "corp"]
                data["X"] = np.repeat(data["X"], 2, axis=1)
                data["target_specs"]["revenue"]["node_idx"] = node
                with self.subTest(container=type(names).__name__, node=node):
                    with self.assertRaisesRegex(ValueError, "explicit valid node_idx required"):
                        t.validate_temporal_cache(data)

    def test_valid_cache_accepts_legacy_numpy_integers_and_list_indices(self):
        data = cache_fixture()
        before = deepcopy(data)
        t.validate_temporal_cache(data)
        for key in ("monthly_index", "time_index"):
            data[key] = data[key].strftime("%Y-%m-%d").tolist()
        data["X"] = data["X"].tolist()
        spec = data["target_specs"]["revenue"]
        spec["lead"] = np.int64(3)
        spec["node_idx"] = False
        t.validate_temporal_cache(data)
        np.testing.assert_array_equal(spec["y"], before["target_specs"]["revenue"]["y"])

    def test_rejects_missing_schema_policy_and_required_cache_fields(self):
        for field, message in [("temporal_schema", "Incompatible temporal cache schema"),
                               ("feature_policy", "separately at each origin"),
                               ("monthly_index", "requires origin index"),
                               ("time_index", "requires origin index"),
                               ("X", "requires origin index"), ("target_specs", "requires origin index")]:
            data = cache_fixture()
            del data[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                t.validate_temporal_cache(data)

    def test_rejects_bad_origin_alias_timezone_order_duplicates_and_missing(self):
        data = cache_fixture()
        data["time_index"] = data["time_index"] + pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "must equal canonical"):
            t.validate_temporal_cache(data)
        for replacement, message in [(data["monthly_index"].tz_localize("UTC"), "without timezone"),
                                     (data["monthly_index"][::-1], "Invalid origin index"),
                                     (["2020-01-31", "2020-01-31"], "Invalid origin index"),
                                     ([pd.NaT], "Invalid origin index")]:
            data = cache_fixture()
            data["monthly_index"] = data["time_index"] = replacement
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                t.validate_temporal_cache(data)

    def test_rejects_bad_features_and_node_metadata(self):
        for field, replacement, message in [("X", np.zeros((48, 1)), "nonempty"),
                ("X", np.zeros((48, 0, 1)), "nonempty"), ("X", np.full((48, 1, 7), np.inf), "finite nonempty"),
                ("X", np.zeros((47, 1, 7)), "different lengths"),
                ("node_names", [], "Node metadata"), ("node_names", ["firm", "firm"], "Node metadata"),
                ("node_class", [], "Node metadata"), ("node_class", ["other"], "Unknown node class")]:
            data = cache_fixture()
            data[field] = replacement
            with self.subTest(field=field, message=message), self.assertRaisesRegex(ValueError, message):
                t.validate_temporal_cache(data)

    def test_rejects_incomplete_target_policy_and_node_identity(self):
        for field, value, message in [("node_idx", -1, "valid node_idx"), ("node_idx", 1, "valid node_idx"),
                ("node_idx", 0., "valid node_idx"), ("series", "other", "series must match"),
                ("target_mode", "nowcast", "forecast target_mode"), ("lead", 0, "positive nominal lead"),
                ("lead", "3", "positive nominal lead"), ("scoring_policy", "latest", "scoring policy")]:
            data = cache_fixture()
            data["target_specs"]["revenue"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                t.validate_temporal_cache(data)
        data = cache_fixture()
        del data["target_specs"]["revenue"]["history_events"]
        with self.assertRaisesRegex(ValueError, "version history"):
            t.validate_temporal_cache(data)

    def test_rejects_bad_label_shapes_infinity_and_missing_finite_metadata(self):
        for field in t.LABEL_COLUMNS:
            for remove in (True, False):
                data = cache_fixture()
                spec = data["target_specs"]["revenue"]
                if remove:
                    del spec[field]
                else:
                    spec[field] = spec[field][:-1]
                with self.subTest(field=field, remove=remove), self.assertRaisesRegex(ValueError, "missing or misaligned"):
                    t.validate_temporal_cache(data)
        data = cache_fixture()
        data["target_specs"]["revenue"]["y"][0] = np.inf
        with self.assertRaisesRegex(ValueError, "never infinite"):
            t.validate_temporal_cache(data)
        for field in t.LABEL_COLUMNS[1:]:
            data = cache_fixture()
            spec = data["target_specs"]["revenue"]
            p = np.flatnonzero(np.isfinite(spec["y"]))[0]
            spec[field][p] = None if field == "version" else np.datetime64("NaT")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"finite labels require {field}"):
                t.validate_temporal_cache(data)

    def test_rejects_bad_label_intervals_availability_origins_and_duplicate_identity(self):
        for field, value, message in [("period_start", "2022-01-01", "invalid label interval"),
                ("period_start", "2020-10-31", "forecast origins must precede")]:
            data = cache_fixture()
            spec = data["target_specs"]["revenue"]
            p = np.flatnonzero(np.isfinite(spec["y"]))[0]
            spec[field][p] = np.datetime64(value)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                t.validate_temporal_cache(data)
        data = cache_fixture()
        spec = data["target_specs"]["revenue"]
        p = np.flatnonzero(np.isfinite(spec["y"]))[0]
        spec["known_at"][p] = np.datetime64("2020-01-01")
        t.validate_temporal_cache(data)
        data = cache_fixture()
        spec = data["target_specs"]["revenue"]
        p = np.flatnonzero(np.isfinite(spec["y"]))[0]
        for field in t.LABEL_COLUMNS:
            spec[field][p - 1] = spec[field][p]
        with self.assertRaisesRegex(ValueError, "scoring interval may occur only once"):
            t.validate_temporal_cache(data)


class FeatureTests(unittest.TestCase):
    def test_monthly_features_use_each_origins_vintage_and_keep_missing_months(self):
        frame = monthly_frame()
        origins = pd.DatetimeIndex(["2019-12-31", "2020-08-31", "2021-07-31"])
        before = deepcopy(frame)
        got = t.causal_node_features(frame, origins, ["x", "absent"],
                                     {"x": "positive_level"}, {"x": "M"})
        self.assertEqual(got.shape, (3, 2, 7))
        self.assertEqual(got.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(got[0, 0, :5], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(got[:, 1, 4], [1, 1, 1])
        np.testing.assert_allclose(got[1, 0, :5], [106, 106/105 - 1, .06, 31/30.4375, 0], rtol=1e-6)
        np.testing.assert_allclose(got[1, 0, 5:], [np.sin(2*np.pi*8/12), np.cos(2*np.pi*8/12)], atol=1e-7)
        future = frame.copy()
        future.loc[future.known_at > origins[-1], "value"] = 9999
        np.testing.assert_array_equal(got, t.causal_node_features(future, origins, ["x", "absent"],
                                                               {"x": "positive_level"}, {"x": "M"}))
        missing = frame.loc[frame.period_end != pd.Timestamp("2020-06-30")]
        self.assertEqual(t.causal_node_features(missing, origins[1:2], ["x"], {"x": "rate"}, {"x": "M"})[0, 0, 4], 1)
        assert_frame_equal(frame, before)

    def test_revision_changes_later_feature_vintage_only(self):
        origins = pd.DatetimeIndex(["2020-03-01", "2020-05-01"])
        frame = revisions().iloc[:2]
        got = t.causal_node_features(frame, origins, ["x"], {"x": "positive_level"}, {"x": "M"})
        np.testing.assert_array_equal(got[:, 0, 0], [100, 150])

    def test_daily_features_aggregate_only_completed_available_months(self):
        frame = event_frame([
            ["oil", "2020-01-02", "2020-01-02", "2020-01-03", 10., "a"],
            ["oil", "2020-01-03", "2020-01-03", "2020-01-04", -2., "b"],
            ["oil", "2020-01-02", "2020-01-02", "2020-03-01", 30., "c"],
            ["oil", "2020-02-01", "2020-02-01", "2020-02-02", 100., "d"],
        ])
        got = t.causal_node_features(frame, ["2020-01-15", "2020-02-15", "2020-03-15"],
                                     ["oil"], {"oil": "signed_price"}, {"oil": "D"})
        np.testing.assert_array_equal(got[:, 0, 0], [0, 4, 100])
        self.assertEqual(got[0, 0, 4], 1)
        self.assertAlmostEqual(got[2, 0, 1], 86)
        self.assertAlmostEqual(got[1, 0, 3], 43/30.4375, places=6)

    def test_fiscal_features_exact_year_ago_match_and_missing_denominator(self):
        frame = fiscal_frame()
        origins = ["2020-02-01", "2021-04-15", "2022-04-15"]
        got = t.causal_node_features(frame, origins, ["firm"], {}, {"firm": "fiscal_quarter"})
        np.testing.assert_array_equal(got[:, 0, 0], [0, 130, 260])
        np.testing.assert_allclose(got[1:, 0, 1], [.3, .3], rtol=1e-6)
        np.testing.assert_array_equal(got[:, 0, 2], [0, 0, 0])
        np.testing.assert_array_equal(got[:, 0, 4], [1, 1, 1])
        for altered in (frame.assign(value=0), frame.iloc[2:]):
            self.assertEqual(t.causal_node_features(altered, origins[1:2], ["firm"], {},
                                                    {"firm": "fiscal_quarter"})[0, 0, 1], 0)

    def test_unknown_frequency_is_rejected_when_observations_are_available(self):
        with self.assertRaisesRegex(ValueError, "Unsupported source frequency"):
            t.causal_node_features(revisions(), ["2020-03-01"], ["x"], {"x": "rate"}, {"x": "W"})


class ImportTests(unittest.TestCase):
    def test_legacy_wrapper_reexports_exact_function_objects(self):
        path = Path(__file__).resolve().parents[2] / "notebook" / "abacus_temporal.py"
        spec = importlib.util.spec_from_file_location("legacy_temporal_wrapper_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(len(module.__all__), 21)
        for name in module.__all__:
            self.assertIs(getattr(module, name), getattr(t, name))

    def test_installed_import_outside_checkout_is_inert(self):
        code = r'''
import builtins
import importlib.abc
import os
from pathlib import Path
import socket
import sys
import numpy
import pandas

attempts = []
def denied(*args, **kwargs):
    attempts.append("side effect")
    raise AssertionError("unexpected side effect")
class NoEngines(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "torch_geometric", "xgboost", "statsmodels", "streamlit", "plotly", "pydantic", "requests", "google"}:
            denied()
sys.meta_path.insert(0, NoEngines())
socket.socket = denied
socket.create_connection = denied
os.environ.__class__.__getitem__ = denied
os.environ.__class__.get = denied
os.getenv = denied
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if Path(name).name.startswith(".env"):
            denied()
sys.addaudithook(audit)
from abacus_core import temporal
assert temporal.TEMPORAL_SCHEMA == "abacus-events-v1"
assert temporal.__file__ and Path(temporal.__file__).is_file()
assert not attempts
assert not {"torch", "streamlit", "pydantic", "requests", "xgboost"} & sys.modules.keys()
print("installed temporal import: inert")
'''
        with tempfile.TemporaryDirectory(prefix="abacus-temporal-import-") as tmp:
            result = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=tmp,
                                    env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                                    text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("installed temporal import: inert", result.stdout)

    def test_alfred_and_cache_import_order_keeps_shared_selector_identity(self):
        project = Path(__file__).resolve().parents[2]
        for order in (("abacus_core.alfred", "abacus_core.cache"),
                      ("abacus_core.cache", "abacus_core.alfred")):
            code = f'''
import importlib
from abacus_core import temporal
original = temporal.events_asof
for name in {order!r}:
    importlib.import_module(name)
assert temporal.events_asof is original
assert importlib.import_module("abacus_core.alfred").events_asof is original
assert importlib.import_module("abacus_core.cache")._temporal.events_asof is original
print("stable", {order!r})
'''
            result = subprocess.run([sys.executable, "-B", "-c", code], cwd=project,
                                    text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("stable", result.stdout)

    def test_pandas_narrowing_checks_actual_scalar_and_dtype(self):
        self.assertEqual(t._timestamp(pd.Timestamp("2020-01-01")), pd.Timestamp("2020-01-01"))
        with self.assertRaises(TypeError):
            t._timestamp("2020-01-01")
        self.assertTrue(t._float_series(pd.Series([1.], dtype=float)))
        self.assertFalse(t._float_series(pd.Series(["1"])))
        self.assertFalse(t._float_series([1.]))


if __name__ == "__main__":
    unittest.main()



def tombstone_frame(rows):
    return pd.DataFrame(rows, columns=t.TOMBSTONE_COLUMNS)


class PreparedStateSelectionTest(unittest.TestCase):
    """A stateful frame validated once selects identically at every origin.

    Expectations are literal rows, not calls to ``events_asof_state`` (whose
    stateful branch now delegates to the function under test).  The fixture is
    deliberately out of canonical order, has a tombstone as the earliest
    disclosure of two periods, and carries two finite versions of one period,
    so a selector that skips normalization, drops the first-finite filter, or
    always keeps the last version produces a different frame.
    """

    ROWS = [
        ["x", "2020-02-01", "2020-02-29", "2020-03-15", 110., "c", "finite"],
        ["y", "2020-01-01", "2020-01-31", "2020-03-01", 5., "d", "finite"],
        ["x", "2020-01-01", "2020-01-31", "2020-04-10", 150., "b", "finite"],
        ["x", "2020-01-01", "2020-01-31", "2020-02-10", np.nan, "w1", "withdrawn"],
        ["y", "2020-01-01", "2020-01-31", "2020-02-05", np.nan, "m1", "missing"],
        ["x", "2020-01-01", "2020-01-31", "2020-02-20", 100., "a", "finite"],
    ]

    def setUp(self):
        self.prepared = t.validate_tombstone_events(tombstone_frame(self.ROWS))

    def expected(self, *versions):
        rows = [row for row in self.ROWS if row[5] in versions]
        if not rows:
            return self.prepared.iloc[0:0].reset_index(drop=True)
        return t.validate_tombstone_events(tombstone_frame(rows))

    def test_latest_available_state_per_interval(self):
        cases = {
            "2020-02-15": ("w1", "m1"),
            "2020-02-25": ("a", "m1"),
            "2020-03-20": ("a", "c", "d"),
            "2020-04-30": ("b", "c", "d"),
        }
        for origin, versions in cases.items():
            with self.subTest(origin=origin):
                assert_frame_equal(t.select_state_asof(self.prepared, origin),
                                   self.expected(*versions))

    def test_first_disclosure_keeps_earliest_finite_only(self):
        cases = {
            "2020-02-15": (),
            "2020-02-25": ("a",),
            "2020-04-30": ("a", "c", "d"),
        }
        for origin, versions in cases.items():
            with self.subTest(origin=origin):
                assert_frame_equal(t.select_state_asof(self.prepared, origin, first=True),
                                   self.expected(*versions))

    def test_output_is_canonically_ordered_and_reindexed(self):
        selected = t.select_state_asof(self.prepared, "2020-04-30")
        self.assertEqual(selected.index.tolist(), [0, 1, 2])
        self.assertEqual(list(zip(selected.series, selected.version)),
                         [("x", "b"), ("x", "c"), ("y", "d")])

    def test_tz_aware_origin_and_no_mutation(self):
        before = self.prepared.copy(deep=True)
        aware = t.select_state_asof(self.prepared, pd.Timestamp("2020-02-25", tz="UTC"))
        assert_frame_equal(aware, self.expected("a", "m1"))
        assert_frame_equal(self.prepared, before)

    def test_events_asof_state_still_validates_raw_input(self):
        bad = tombstone_frame(self.ROWS + [
            ["x", "2020-01-01", "2020-01-31", "2020-02-20", 999., "a", "finite"]])
        with self.assertRaisesRegex(ValueError, "Conflicting finite values"):
            t.events_asof_state(bad, "2020-04-30")


class TombstoneTemplateTest(unittest.TestCase):
    """A tombstone row inherits the per-series metadata of its interval's finite row."""

    TEMPLATE_COLUMNS = ("native_cadence", "provider_frequency", "period_policy", "availability_convention")

    def assert_inherits(self, frame, reference):
        """Every masked row carries its series' finite metadata from ``reference``."""
        finite = reference.loc[reference.state.eq("finite")]
        masked = frame.loc[~frame.state.eq("finite")]
        self.assertFalse(masked.empty)
        for _, row in masked.iterrows():
            same = finite.loc[finite.series == row.series]
            self.assertFalse(same.empty)
            for column in self.TEMPLATE_COLUMNS:
                with self.subTest(column=column, version=row.version):
                    self.assertIsNotNone(row[column])
                    self.assertEqual(row[column], same.iloc[0][column])

    def test_state_history_and_asof_state_carry_template_metadata(self):
        frame = alfred_withdrawal_frame()
        history = t.events_with_state(frame)
        self.assert_inherits(history, history)
        self.assert_inherits(t.events_asof_state(frame, "2020-03-11"), history)


class _CountingPayload:
    """A metadata value that counts how often pandas deep-copies it."""

    def __init__(self):
        self.copies = 0

    def __deepcopy__(self, memo):
        self.copies += 1
        return self


class AttrsCopyCountTest(unittest.TestCase):
    """Validators must not pay a metadata deep copy for every pandas step.

    A snapshot frame carries a payload of one dict per raw observation (689,671
    on the v5 snapshot), and pandas deep-copies ``attrs`` inside ``__finalize__``
    on almost every operation.  The contract stays: the returned frame carries
    an independent copy of the caller's metadata, and the caller's frame is
    unchanged.
    """

    def cases(self):
        stateful = tombstone_frame(PreparedStateSelectionTest.ROWS)
        return (
            ("validate_events", t.validate_events, revisions(), 1),
            ("validate_tombstone_events", t.validate_tombstone_events, stateful, 1),
            ("events_with_state", t.events_with_state, alfred_withdrawal_frame(), 3),
            ("events_asof_state", lambda frame: t.events_asof_state(frame, "2020-03-11"),
             alfred_withdrawal_frame(), 3),
        )

    def test_attrs_are_deep_copied_at_most_once_per_validator(self):
        for name, function, frame, bound in self.cases():
            with self.subTest(function=name):
                sentinel = _CountingPayload()
                frame.attrs["payload"] = sentinel
                frame.attrs["rows"] = [{"value": 1}]
                result = function(frame)
                self.assertLessEqual(sentinel.copies, bound, name)
                self.assertIs(result.attrs["payload"], sentinel)
                self.assertEqual(result.attrs["rows"], [{"value": 1}])
                result.attrs["rows"][0]["value"] = 2
                self.assertEqual(frame.attrs["rows"], [{"value": 1}], "caller metadata must stay isolated")
                self.assertIn("payload", frame.attrs, "caller frame must keep its metadata")
