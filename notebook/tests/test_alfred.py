"""Mocked ALFRED adapter tests; no credentials, network, fits or inference."""
import copy
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from types import ModuleType
import unittest
from unittest.mock import patch

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = ROOT / "resources/history/dm1-v1"
sys.path.insert(0, str(ROOT / "notebook"))

import abacus_alfred as alfred
from abacus_series import load_series_config
from abacus_temporal import (EVENT_COLUMNS, causal_node_features, events_asof, first_disclosed,
                             history_asof, validate_events)


class Response:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.exceptions.HTTPError("raw response body should not leak")
            error.response = self
            raise error

    def json(self):
        return self.payload


def obs(date, realtime_start, value="100", realtime_end="9999-12-31"):
    return {"date": date, "realtime_start": realtime_start,
            "realtime_end": realtime_end, "value": value}


class AlfredAdapterTests(unittest.TestCase):
    def setUp(self):
        network = patch("socket.socket.connect", side_effect=AssertionError("Network is forbidden"))
        connection = network.start()
        self.addCleanup(network.stop)
        self.addCleanup(lambda: self.assertEqual(connection.call_count, 0))
        credentials = patch.object(alfred, "_read_fred_key",
                                   side_effect=AssertionError("Unmocked credential read"))
        credentials.start()
        self.addCleanup(credentials.stop)
        registry, _contract = load_series_config(LEGACY_ROOT)
        self.rows = {row["id"]: row for row in registry["series"]}

    def metadata(self, sid):
        row = self.rows[sid]
        return {"frequency_short": row["native_cadence"],
                "frequency": row["provider_frequency"]}

    def run_fetch(self, sid, payloads, **options):
        calls = []
        queue = list(payloads)

        def transport(url, params, timeout):
            self.assertEqual(timeout, 30)
            if url.endswith("/series"):
                return Response({"seriess": [self.metadata(sid)]})
            calls.append(params["offset"])
            return Response(queue.pop(0))

        with patch("abacus_alfred._read_fred_key", return_value="fixture"):
            return alfred.build_macro_frame([sid], "2020-01-01", "2020-12-31",
                                            declarations=[self.rows[sid]],
                                            transport=transport, **options), calls

    def normalize(self, observations, sid="CPIAUCSL", **options):
        declaration = self.rows[sid]
        policy = {key: declaration[key] for key in
                  ("native_cadence", "provider_frequency", "period_policy")}
        return alfred.normalize_alfred_observations(sid, observations, **(policy | options))

    def test_configured_public_facade_uses_selected_declarations(self):
        calls = []

        def transport(url, params, timeout):
            calls.append((url.rsplit("/", 1)[-1], params["series_id"]))
            if url.endswith("/series"):
                return Response({"seriess": [self.metadata(params["series_id"])]})
            return Response({"count": 1, "offset": 0, "observations": [
                obs("2020-01-01", "2020-02-10")]})

        with patch.object(alfred, "_read_fred_key", return_value="fixture"):
            frame = alfred.build_macro_frame_from_config(
                LEGACY_ROOT, "2020-01-01", "2020-12-31", transport=transport)
        self.assertEqual(frame.series.tolist(), ["CPIAUCSL", "UNRATE"])
        self.assertEqual(calls, [(endpoint, sid) for sid in ("CPIAUCSL", "UNRATE")
                                 for endpoint in ("series", "observations")])
        self.assertEqual(events_asof(frame, "2020-02-10").shape[0], 0)
        self.assertEqual(events_asof(frame, "2020-02-11").value.tolist(), [100., 100.])
        self.assertEqual(frame.attrs["period_policies"],
                         {"CPIAUCSL": "calendar_month", "UNRATE": "calendar_month"})

    def test_never_valid_holidays_preserve_raw_missing_evidence(self):
        observations = [obs(f"2020-01-{day:02}", "2020-01-15",
                            "." if day in (1, 4) else "60") for day in range(1, 11)]
        frame, _ = self.run_fetch("DCOILWTICO", [{"count": 10, "observations": observations}])
        self.assertEqual(len(frame), 8)
        self.assertEqual(len(frame.attrs["raw_observations"]), 10)
        self.assertEqual([row["date"] for row in frame.attrs["raw_missing_observations"]],
                         ["2020-01-01", "2020-01-04"])
        self.assertTrue(events_asof(frame, "2020-01-15").empty)
        self.assertEqual(len(events_asof(frame, "2020-01-16")), 8)

    def test_missing_before_first_valid_release_stays_unavailable(self):
        frame = self.normalize([
            obs("2020-01-01", "2020-02-10", ".", "2020-03-09"),
            obs("2020-01-01", "2020-03-10", "100"),
        ])
        self.assertTrue(events_asof(frame, "2020-03-10").empty)
        self.assertEqual(events_asof(frame, "2020-03-11").value.tolist(), [100.])
        self.assertEqual(first_disclosed(frame).version.tolist(), ["2020-03-10"])
        self.assertEqual(len(frame.attrs["raw_missing_observations"]), 1)

    def test_empty_normalization_retains_missing_and_date_provenance(self):
        for value in (".", None):
            with self.subTest(value=value):
                frame = self.normalize([obs("2020-01-01", "2020-02-10", value)])
                self.assertTrue(frame.empty)
                self.assertEqual(frame.attrs["raw_missing_observations"][0]["value"], value)
                self.assertIsNone(frame.attrs["date_provenance"]["verified_source_release_timestamp"])
        self.assertEqual(self.normalize([]).attrs["raw_observations"], [])

    def test_fetched_empty_or_all_missing_series_fail_without_fallback(self):
        for observations in ([], [obs("2020-01-01", "2020-02-10", ".")]):
            with self.subTest(observations=observations), self.assertRaisesRegex(ValueError, "no usable"):
                self.run_fetch("CPIAUCSL", [{"count": len(observations), "observations": observations}])

    def test_closed_validity_gaps_overlaps_and_raw_duplicates_fail(self):
        scenarios = [
            [obs("2020-01-01", "2020-02-10", "100", "2020-03-01")],
            [obs("2020-01-01", "2020-02-10", "100", "2020-05-08"),
             obs("2020-01-01", "2020-05-10", "110")],
            [obs("2020-01-01", "2020-02-10", "100", "2020-05-10"),
             obs("2020-01-01", "2020-05-10", "110")],
            [obs("2020-01-01", "2020-02-10"), obs("2020-01-01", "2020-02-10")],
            [obs("2020-01-01", "2020-02-10"), obs("2020-01-01", "2020-02-10", "200")],
        ]
        for observations in scenarios:
            with self.subTest(observations=observations), self.assertRaises(ValueError):
                self.normalize(observations)

    def test_pagination_checks_offsets_page_size_and_repeated_raw_versions(self):
        first = obs("2020-01-01", "2020-02-10")
        scenarios = [
            ([{"count": 1, "offset": 1, "observations": [first]}], {}),
            ([{"count": 1, "offset": True, "observations": [first]}], {}),
            ([{"count": 2, "observations": [first]},
              {"count": 2, "observations": [first]}], {}),
            ([{"count": 2, "observations": [first]},
              {"count": 2, "observations": [dict(first, value="101")]}], {}),
            ([{"count": 2, "observations": [first, obs("2020-02-01", "2020-03-10")]}],
             {"page_limit": 1}),
        ]
        for pages, options in scenarios:
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                self.run_fetch("CPIAUCSL", pages, **options)

    def test_boundary_rejects_unsafe_numeric_and_nonstring_policy_inputs(self):
        class NumericProtocol:
            def __float__(self):
                raise AssertionError("Numeric protocol must not be called")

            def __str__(self):
                raise AssertionError("String protocol must not be called")

        for value in (True, False, {}, [], NumericProtocol(), 10 ** 400, "nan", "inf"):
            with self.subTest(type=type(value).__name__), self.assertRaises(ValueError):
                self.normalize([obs("2020-01-01", "2020-02-10", value)])
        for options in ({"native_cadence": "X"}, {"native_cadence": True},
                        {"provider_frequency": 1}, {"period_policy": []}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.normalize([obs("2020-01-01", "2020-02-10")], **options)

    def test_fetch_option_limits_fail_before_credentials_or_transport(self):
        invalid = [{"timeout": value} for value in (True, 0, -1, float("inf"), float("nan"), 121, 10 ** 400)]
        invalid += [{"retries": value} for value in (True, -1, 1.5, 6)]
        invalid += [{"page_limit": value} for value in (True, 0, 100001)]
        with patch.object(alfred, "_read_fred_key", side_effect=AssertionError("credential read")):
            for options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31", **options)

    def test_raw_provenance_is_detached_complete_sanitized_and_separate_from_release(self):
        canary = "provenance-secret-canary"
        metadata = {"seriess": [dict(self.metadata("DCOILWTICO"), id="DCOILWTICO",
                                    title="Fixture oil", units="Dollars per Barrel")],
                    "provider_extra": {"keep": ["raw evidence"], "api_key": canary,
                                       "Authorization": "Bearer " + canary,
                                       "url": "https://fred.invalid?api_key=" + canary}}
        pages = [{"count": "2", "offset": "0", "limit": 1,
                  "observations": [obs("2020-01-01", "2020-01-15", ".")]},
                 {"count": "2", "offset": "1", "limit": 1,
                  "observations": [obs("2020-01-02", "2020-01-15", "60.00")]}]
        source = copy.deepcopy(pages)
        queue = list(pages)

        def transport(url, params, timeout):
            self.assertEqual(params["api_key"], canary)
            return Response(metadata if url.endswith("/series") else queue.pop(0))

        before = datetime.now(timezone.utc)
        with patch.object(alfred, "_read_fred_key", return_value=canary):
            frame = alfred.build_macro_frame(["DCOILWTICO"], "2020-01-01", "2020-01-10",
                                             transport=transport, page_limit=1)
        after = datetime.now(timezone.utc)
        evidence = frame.attrs["alfred_acquisition"]["DCOILWTICO"]
        self.assertEqual([page["response"] for page in evidence["observation_pages"]], source)
        self.assertEqual(evidence["metadata"]["response"]["seriess"], metadata["seriess"])
        self.assertEqual(evidence["metadata"]["response"]["provider_extra"],
                         {"keep": ["raw evidence"], "url": "[redacted]"})
        for record in [evidence["metadata"], *evidence["observation_pages"]]:
            retrieved = datetime.fromisoformat(record["retrieved_at_utc"])
            self.assertEqual(retrieved.utcoffset().total_seconds(), 0)
            self.assertLessEqual(before, retrieved)
            self.assertLessEqual(retrieved, after)
            self.assertNotIn("api_key", record["request_scope"]["params"])
        scopes = [page["request_scope"] for page in evidence["observation_pages"]]
        self.assertEqual([scope["params"]["offset"] for scope in scopes], [0, 1])
        self.assertTrue(all(scope["endpoint"] == "series/observations" for scope in scopes))
        self.assertTrue(all(scope["params"]["output_type"] == 1 for scope in scopes))
        self.assertTrue(all(scope["params"]["realtime_start"] == "1776-07-04" for scope in scopes))
        self.assertTrue(all(scope["params"]["realtime_end"] == "9999-12-31" for scope in scopes))
        self.assertEqual(frame.raw_value.tolist(), ["60.00"])
        self.assertEqual(frame.attrs["raw_missing_observations"][0]["value"], ".")
        provenance = frame.attrs["date_provenance"]
        self.assertEqual(provenance["precision"], "day")
        self.assertIsNone(provenance["verified_source_release_timestamp"])
        self.assertEqual(provenance["verified_source_release_timestamp_status"], "absent_unverified")
        self.assertIn("earliest supplied archive", provenance["scoring_truth_policy"])
        self.assertIn("same-count distinct-row", frame.attrs["alfred_provenance"]["pagination_limitation"])
        structured = json.dumps(frame.attrs, allow_nan=False) + frame.to_json(date_format="iso")
        self.assertNotIn(canary, structured)
        self.assertNotIn("api_key", structured)
        self.assertNotIn("https://fred.invalid", structured)
        self.assertEqual(pages, source)
        pages[1]["observations"][0]["value"] = "changed after retrieval"
        metadata["seriess"][0]["title"] = "changed after retrieval"
        self.assertEqual(evidence["observation_pages"][1]["response"], source[1])
        self.assertEqual(evidence["metadata"]["response"]["seriess"][0]["title"], "Fixture oil")

    def test_legacy_monthly_daily_callers_keep_exact_intervals(self):
        for sid, raw_date in (("CPIAUCSL", "2020-01-01"), ("DCOILWTICO", "2020-01-15")):
            for metadata in (self.metadata(sid), {"frequency_short": self.rows[sid]["native_cadence"]}):
                def transport(url, _params, _timeout):
                    return Response({"seriess": [metadata]} if url.endswith("/series") else
                                    {"count": 1, "observations": [obs(raw_date, "2020-02-10")]})

                with self.subTest(sid=sid, metadata=metadata), patch.object(
                        alfred, "_read_fred_key", return_value="fixture"):
                    actual = alfred.build_macro_frame([sid], "2020-01-01", "2020-12-31", transport=transport)
                expected = self.normalize([obs(raw_date, "2020-02-10")], sid=sid)
                pd.testing.assert_frame_equal(actual, expected)

    def test_metadata_types_and_contradictions_fail_in_legacy_and_declared_calls(self):
        invalid = [{key: value} for key in
                   ("id", "frequency_short", "frequency", "units", "seasonal_adjustment")
                   for value in (True, 10, [], {}, None)]
        invalid += [{"frequency_short": "D"}, {"id": "UNRATE"},
                    {"frequency": "Weekly, Ending Monday"}]
        for declared in (False, True):
            for override in invalid:
                metadata = self.metadata("CPIAUCSL") | override
                calls = []

                def transport(url, _params, _timeout):
                    calls.append(url)
                    return Response({"seriess": [metadata]})

                with self.subTest(declared=declared, override=override), patch.object(
                        alfred, "_read_fred_key", return_value="fixture"), self.assertRaises(ValueError):
                    alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31",
                                             declarations=[self.rows["CPIAUCSL"]] if declared else None,
                                             transport=transport)
                self.assertEqual(len(calls), 1)

        for field in ("units", "seasonal_adjustment"):
            with self.subTest(field=field), patch.object(alfred, "_read_fred_key", return_value="fixture"), \
                    self.assertRaisesRegex(ValueError, "contradict"):
                alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31",
                                         declarations=[self.rows["CPIAUCSL"]],
                                         transport=lambda *_: Response({"seriess": [
                                             self.metadata("CPIAUCSL") | {field: "contradiction"}]}))

    def test_invalid_declarations_ids_and_request_dates_fail_before_credentials(self):
        for field in ("id", "native_cadence", "period_policy", "provider_frequency", "units",
                      "seasonal_adjustment"):
            for value in (True, 10, [], None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31",
                                             declarations=[self.rows["CPIAUCSL"] | {field: value}])
        for ids in ([True], [3], [[]], [""], ["CPIAUCSL", "CPIAUCSL"], "CPIAUCSL"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                alfred.build_macro_frame(ids, "2020-01-01", "2020-12-31")
        for start, end in ((True, "2020-12-31"), ("2020-01-01", None),
                           ("2020-12-31", "2020-01-01"), ("2020-02-30", "2020-12-31")):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                alfred.build_macro_frame(["CPIAUCSL"], start, end)
        with self.assertRaisesRegex(ValueError, "declaration"):
            alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31", declarations=[])
        with self.assertRaisesRegex(ValueError, "snapshots"):
            alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31", as_of="2020-06-01")

    def test_future_revision_values_do_not_change_earlier_snapshots_or_scoring_truth(self):
        original = self.normalize([obs("2020-01-01", "2020-02-10", "100")])
        revised = self.normalize([obs("2020-01-01", "2020-05-10", "9999"),
                                  obs("2020-01-01", "2020-02-10", "100", "2020-05-09")])
        for origin in ("2020-02-10", "2020-02-11", "2020-05-10T23:59:59+00:00"):
            pd.testing.assert_frame_equal(events_asof(original, origin)[list(EVENT_COLUMNS)],
                                          events_asof(revised, origin)[list(EVENT_COLUMNS)])
        self.assertEqual(events_asof(revised, "2020-05-11").value.tolist(), [9999.])
        pd.testing.assert_frame_equal(first_disclosed(original)[list(EVENT_COLUMNS)],
                                      first_disclosed(revised)[list(EVENT_COLUMNS)])
        self.assertIs(alfred.validate_events, validate_events)
        self.assertIs(alfred.events_asof, events_asof)

    def test_malformed_counts_offsets_and_limits_are_rejected(self):
        for field in ("count", "offset", "limit"):
            for value in (True, False, None, {}, [], 1.0, "1.0", "-1", "NaN", "9" * 5000):
                payload = {"count": 1, "offset": 0, "observations": [obs("2020-01-01", "2020-02-10")],
                           field: value}
                with self.subTest(field=field, value_type=type(value).__name__), self.assertRaises(ValueError):
                    self.run_fetch("CPIAUCSL", [payload])
        for value in (0, 100001):
            with self.subTest(limit=value), self.assertRaises(ValueError):
                self.run_fetch("CPIAUCSL", [{"count": 1, "limit": value, "observations": [
                    obs("2020-01-01", "2020-02-10")]}])

    def test_short_pages_and_string_counts_offsets_finish_at_actual_row_count(self):
        frames, offsets = self.run_fetch("CPIAUCSL", [
            {"count": "2", "offset": "0", "observations": [obs("2020-01-01", "2020-02-10")]},
            {"count": "2", "offset": "1", "observations": [obs("2020-02-01", "2020-03-10")]},
        ], page_limit=10)
        self.assertEqual(offsets, [0, 1])
        self.assertEqual(frames.period_end.tolist(), [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")])

    def test_parser_and_transport_failures_have_no_secret_in_structured_errors_or_tracebacks(self):
        canary = "Q7canary!X"

        def fail_transport(*_):
            error = ValueError(canary)
            error.details = {"api_key": canary}
            raise error

        actions = [lambda: alfred.fred_get_json("anything/" + canary, {"api_key": canary},
                                                transport=fail_transport),
                   lambda: alfred.fred_get_json("series?api_key=" + canary, {"api_key": canary},
                                                transport=fail_transport),
                   lambda: self.run_fetch("CPIAUCSL", [{"count": canary, "observations": []}]),
                   lambda: self.normalize([obs("2020-01-01", "2020-02-10", canary)]),
                   lambda: self.normalize([obs("2020-01-01", "2020-02-10")], provider_frequency=canary)]
        for field in ("date", "realtime_start", "realtime_end"):
            row = obs("2020-01-01", "2020-02-10") | {field: canary}
            actions.append(lambda row=row: self.normalize([row]))
        output = io.StringIO()
        for index, action in enumerate(actions):
            with self.subTest(case=index), redirect_stdout(output), redirect_stderr(output):
                try:
                    action()
                except (ValueError, RuntimeError) as error:
                    trace = traceback.format_exc()
                    structured = json.dumps({"message": str(error), "args": error.args,
                                             "details": vars(error), "cause": repr(error.__cause__)})
                    self.assertNotIn(canary, trace + structured)
                else:
                    self.fail("Unsafe input was accepted")
        self.assertEqual(output.getvalue(), "")

    def test_source_embedding_uses_explicit_module_imports_with_no_name_or_resources(self):
        source = (ROOT / "notebook/abacus_alfred.py").read_text()
        temporal = ModuleType("abacus_temporal")
        exec(compile((ROOT / "notebook/abacus_temporal.py").read_text(),
                     "<embedded_temporal>", "exec"), temporal.__dict__)
        observations = [obs("2020-01-01", "2020-02-10", "100", "2020-05-09"),
                        obs("2020-01-01", "2020-05-10", "120")]
        expected = self.normalize(observations)
        declarations = [self.rows["CPIAUCSL"]]
        metadata = self.metadata("CPIAUCSL")

        def transport(url, _params, _timeout):
            return Response({"seriess": [metadata]} if url.endswith("/series") else
                            {"count": 2, "observations": observations})

        for context in ({}, {"__name__": "__main__"},
                        {"__name__": "unregistered.context", "__package__": "missing.package"}):
            with self.subTest(context=context), patch.dict(
                    sys.modules, {"abacus_temporal": temporal, "abacus_series": None}), \
                    patch.object(sys, "path", []):
                ns = dict(context)
                exec(compile(source, "<embedded_alfred>", "exec"), ns)
                self.assertNotIn("__file__", ns)
                self.assertIs(ns["validate_events"], temporal.validate_events)
                actual = ns["normalize_alfred_observations"](
                    "CPIAUCSL", observations, native_cadence="M", provider_frequency="Monthly",
                    period_policy="calendar_month")
                pd.testing.assert_frame_equal(actual, expected)
                self.assertEqual(actual.attrs, expected.attrs)
                ns["_read_fred_key"] = lambda: "fixture"
                fetched = ns["build_macro_frame"](["CPIAUCSL"], "2020-01-01", "2020-12-31",
                                                   declarations=declarations, transport=transport)
                pd.testing.assert_frame_equal(fetched, expected)
                for origin in ("2020-02-10", "2020-04-01", "2020-06-01"):
                    pd.testing.assert_frame_equal(ns["events_asof"](fetched, origin),
                                                  events_asof(expected, origin))
                with self.assertRaisesRegex(ValueError, "terminal finite"):
                    ns["normalize_alfred_observations"](
                        "CPIAUCSL", [obs("2020-01-01", "2020-02-10", "100", "2020-03-01")],
                        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")
                with self.assertRaises(ModuleNotFoundError):
                    ns["load_series_config"]("/unavailable-resource-root")
                with self.assertRaises(ModuleNotFoundError):
                    ns["selected_series"]({}, {})

    def test_missing_temporal_import_is_visible_even_with_ambient_names(self):
        source = (ROOT / "notebook/abacus_alfred.py").read_text()
        ambient = {"EVENT_COLUMNS": EVENT_COLUMNS, "validate_events": validate_events,
                   "events_asof": events_asof, "first_disclosed": first_disclosed}
        with patch.dict(sys.modules, {"abacus_core.temporal": None}), self.assertRaises(ModuleNotFoundError):
            exec(compile(source, "<missing_dependency>", "exec"), ambient)

    def test_direct_import_is_offline_inert_and_has_no_model_dependencies(self):
        script = r'''
import builtins
import os
import socket
import sys
from unittest.mock import patch
import pandas

blocked = {"requests", "google", "torch", "torch_geometric", "xgboost", "statsmodels",
           "streamlit", "plotly", "abacus_baselines", "abacus_series", "notebook", "_build_final"}
attempts = []
original_import = builtins.__import__
original_getitem = os._Environ.__getitem__

def checked_import(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        attempts.append("import:" + name)
        raise AssertionError("Forbidden import")
    return original_import(name, *args, **kwargs)

def checked_environment(self, key):
    if key == "FRED_API_KEY":
        attempts.append("credential")
        raise AssertionError("Forbidden credential access")
    return original_getitem(self, key)

def blocked_network(*args, **kwargs):
    attempts.append("network")
    raise AssertionError("Forbidden network access")

with patch("builtins.__import__", checked_import), \
     patch.object(os._Environ, "__getitem__", checked_environment), \
     patch("socket.socket.connect", blocked_network), \
     patch("socket.create_connection", blocked_network):
    import abacus_alfred
    assert abacus_alfred.alfred_interval("2020-01-01", "calendar_month")[1].day == 31
    assert callable(abacus_alfred.build_macro_frame_from_config)
    assert not attempts, attempts
assert not blocked.intersection(sys.modules), blocked.intersection(sys.modules)
print("inert import verified")
'''
        with tempfile.TemporaryDirectory(prefix="abacus-s0-import-") as directory:
            completed = subprocess.run([sys.executable, "-c", script], cwd=directory,
                                       env={"PYTHONPATH": str(ROOT / "notebook"),
                                            "PYTHONDONTWRITEBYTECODE": "1"},
                                       capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "inert import verified\n")

    def test_terminal_missing_gaps_and_missing_only_closed_periods(self):
        for value in (".", None):
            with self.subTest(value=value, start="2020-05-10"):
                terminal = self.normalize([obs("2020-01-01", "2020-02-10", "100", "2020-05-09"),
                                           obs("2020-01-01", "2020-05-10", value)])
                self.assertEqual(terminal.value.tolist(), [100.])
                self.assertTrue(events_asof(terminal, "2020-05-11").empty)
            with self.subTest(value=value, start="2020-06-01"), \
                    self.assertRaisesRegex(ValueError, "contiguous"):
                self.normalize([obs("2020-01-01", "2020-02-10", "100", "2020-05-09"),
                                obs("2020-01-01", "2020-06-01", value)])
        with self.assertRaisesRegex(ValueError, "terminal withdrawal"):
            self.normalize([obs("2020-01-01", "2020-02-10", "100", "2020-05-09"),
                            obs("2020-01-01", "2020-05-10", ".", "2020-06-09")])
        missing = self.normalize([obs("2020-01-01", "2020-02-10", ".", "2020-02-28")])
        self.assertTrue(missing.empty)
        self.assertEqual(missing.attrs["raw_missing_observations"][0]["realtime_end"], "2020-02-28")
        delayed = self.normalize([obs("2020-01-01", "2020-02-10", ".", "2020-03-09"),
                                  obs("2020-01-01", "2020-03-10", "100")])
        self.assertTrue(events_asof(delayed, "2020-03-10").empty)
        self.assertEqual(events_asof(delayed, "2020-03-11").value.tolist(), [100.])

    def test_withdrawal_tombstone_preserves_archive_and_asof_consumers(self):
        rows = [
            obs("2020-01-01", "2020-02-10", "100", "2020-03-09"),
            obs("2020-01-01", "2020-03-10", "101", "2020-05-09"),
            obs("2020-01-01", "2020-05-10", ".", "2020-06-09"),
            obs("2020-01-01", "2020-06-10", "102"),
        ]
        frame, _ = self.run_fetch("CPIAUCSL", [{"count": 4, "observations": rows}])
        expected_missing = [{"series": "CPIAUCSL", "date": "2020-01-01",
                             "realtime_start": "2020-05-10", "realtime_end": "2020-06-09",
                             "value": "."}]
        self.assertEqual(frame.value.tolist(), [100., 101., 102.])
        self.assertEqual(frame.attrs["raw_missing_observations"], expected_missing)
        self.assertEqual([row["value"] for row in frame.attrs["raw_observations"]],
                         ["100", "101", ".", "102"])

        origins = ("2020-05-10", "2020-05-11", "2020-06-10", "2020-06-11")
        expected_values = ([101.], [], [], [102.])
        for origin, expected in zip(origins, expected_values):
            with self.subTest(origin=origin):
                self.assertEqual(alfred.events_asof(frame, origin).value.tolist(), expected)
                self.assertEqual(events_asof(frame, origin).value.tolist(), expected)
        self.assertEqual(first_disclosed(frame).value.tolist(), [100.])

        history = history_asof(frame, origins, ["2020-01-31"], "CPIAUCSL")
        self.assertEqual(history[0, 0], 101.)
        self.assertTrue(pd.isna(history[1, 0]))
        self.assertTrue(pd.isna(history[2, 0]))
        self.assertEqual(history[3, 0], 102.)

        features = causal_node_features(
            frame, origins, ["CPIAUCSL"], {"CPIAUCSL": "positive_level"}, {"CPIAUCSL": "M"})
        self.assertEqual(features[:, 0, 0].tolist(), [101., 0., 0., 102.])

    def test_terminal_withdrawal_is_an_open_tombstone(self):
        frame, _ = self.run_fetch("CPIAUCSL", [{"count": 2, "observations": [
            obs("2020-01-01", "2020-02-10", "100", "2020-05-09"),
            obs("2020-01-01", "2020-05-10", None),
        ]}])
        self.assertEqual(frame.value.tolist(), [100.])
        self.assertEqual(frame.attrs["raw_missing_observations"][0]["realtime_end"], "9999-12-31")
        self.assertEqual(events_asof(frame, "2020-05-10").value.tolist(), [100.])
        self.assertTrue(events_asof(frame, "2020-05-11").empty)

    def test_invalid_observation_dates_types_and_economic_availability_fail(self):
        for field in ("date", "realtime_start", "realtime_end"):
            for value in (True, 20200101, [], {}, None, "2020-02-30", "2020-1-01"):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.normalize([obs("2020-01-01", "2020-02-10") | {field: value}])
        for row in (obs("9999-12-31", "2020-02-10"), obs("2020-01-01", "9999-12-31"),
                    obs("2020-01-02", "2020-02-10")):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.normalize([row])
        # Release time is independent of period completion: a value published
        # inside its own reference month (MICH preliminary estimates) is valid,
        # and consumers that need completed periods filter on ``period_end``.
        same_month = self.normalize([obs("2020-01-01", "2020-01-15")])
        self.assertEqual(len(same_month), 1)
        # Availability follows the next-day convention on realtime_start.
        self.assertEqual(same_month.known_at.iloc[0], pd.Timestamp("2020-01-16"))
        self.assertEqual(same_month.period_end.iloc[0], pd.Timestamp("2020-01-31"))
        self.assertTrue(events_asof(same_month, "2020-01-15").empty)
        self.assertEqual(events_asof(same_month, "2020-01-16").value.tolist(), [100.])

    def test_http_and_json_failures_have_bounded_attempts_without_fallback(self):
        for status, expected_attempts in ((401, 1), (404, 1), (429, 6), (503, 6)):
            attempts = []

            def transport(*_):
                attempts.append(status)
                return Response({}, status)

            with self.subTest(status=status), self.assertRaises(RuntimeError):
                alfred.fred_get_json("series", {}, transport=transport, retries=5, timeout=120)
            self.assertEqual(len(attempts), expected_attempts)
        for payload in (None, [], "not an object"):
            with self.subTest(payload=payload), self.assertRaisesRegex(RuntimeError, "malformed JSON"):
                alfred.fred_get_json("series", {}, transport=lambda *_: Response(payload))

    def test_configured_cadence_probe_selection_preserves_daily_weekly_quarterly_policies(self):
        dates = {"DCOILWTICO": "2020-01-15", "ICSA": "2020-01-04", "GDPC1": "2020-01-01"}

        def transport(url, params, _timeout):
            sid = params["series_id"]
            return Response({"seriess": [self.metadata(sid)]} if url.endswith("/series") else
                            {"count": 1, "observations": [obs(dates[sid], "2020-04-30")]})

        with patch.object(alfred, "_read_fred_key", return_value="fixture"):
            frame = alfred.build_macro_frame_from_config(
                LEGACY_ROOT, "2020-01-01", "2020-12-31", purpose="cadence_probes", transport=transport)
        self.assertEqual(frame.attrs["frequencies"], {"DCOILWTICO": "D", "ICSA": "W", "GDPC1": "Q"})
        self.assertEqual(frame.attrs["period_policies"], {"DCOILWTICO": "observation_day",
                         "ICSA": "week_ending_saturday", "GDPC1": "calendar_quarter"})
        self.assertEqual(len(frame.attrs["alfred_acquisition"]), 3)
        self.assertTrue(events_asof(frame, "2020-04-30").empty)
        self.assertEqual(len(events_asof(frame, "2020-05-01")), 3)

    def test_legacy_requests_get_patch_and_public_call_shape_remain_supported(self):
        params = {"series_id": "CPIAUCSL", "api_key": "fixture"}
        with patch("requests.get", return_value=Response({"ok": True})) as get:
            self.assertEqual(alfred.fred_get_json("series", params), {"ok": True})
        get.assert_called_once_with("https://api.stlouisfed.org/fred/series", params=params, timeout=30)

    def test_declared_cpi_slice_paginates_and_preserves_asof_invariance(self):
        events, offsets = self.run_fetch("CPIAUCSL", [
            {"count": 2, "observations": [
                obs("2020-01-01", "2020-02-10", "100", "2020-05-09")]},
            {"count": 2, "observations": [
                obs("2020-01-01", "2020-05-10", "120")]},
        ])
        self.assertEqual(offsets, [0, 1])
        self.assertEqual(events.value.tolist(), [100.0, 120.0])
        self.assertEqual(events.period_start.iloc[0], pd.Timestamp("2020-01-01"))
        self.assertEqual(events.period_end.iloc[0], pd.Timestamp("2020-01-31"))
        self.assertEqual(events.known_at.iloc[0], pd.Timestamp("2020-02-11"))
        self.assertEqual(events.raw_date.tolist(), ["2020-01-01", "2020-01-01"])
        self.assertEqual(events.raw_realtime_end.tolist(), ["2020-05-09", "9999-12-31"])
        self.assertEqual(events["date"].tolist(), ["2020-01-01", "2020-01-01"])
        self.assertEqual(events["realtime_end"].tolist(), ["2020-05-09", "9999-12-31"])
        self.assertEqual(events.attrs["frequencies"], {"CPIAUCSL": "M"})
        self.assertEqual(events.attrs["period_policies"], {"CPIAUCSL": "calendar_month"})

        before_revision = events_asof(events, "2020-04-01")
        after_revision = events_asof(events, "2020-06-01")
        scoring_truth = first_disclosed(events)
        self.assertEqual(before_revision.value.tolist(), [100.0])
        self.assertEqual(after_revision.value.tolist(), [120.0])
        self.assertEqual(scoring_truth.value.tolist(), [100.0])
        self.assertEqual(scoring_truth.version.tolist(), ["2020-02-10"])

    def test_declared_cadence_periods_are_exact_and_labels_are_checked(self):
        cases = [
            ("CPIAUCSL", "2020-01-01", "2020-01-01", "2020-01-31"),
            ("GASREGM", "2020-01-01", "2020-01-31", "2020-01-31"),
            ("DCOILWTICO", "2020-01-15", "2020-01-15", "2020-01-15"),
            ("ICSA", "2020-01-04", "2019-12-29", "2020-01-04"),
            ("NFCI", "2020-01-03", "2019-12-28", "2020-01-03"),
            ("GASREGW", "2020-01-06", "2020-01-06", "2020-01-06"),
            ("GDPC1", "2020-01-01", "2020-01-01", "2020-03-31"),
        ]
        for sid, raw_date, start, end in cases:
            with self.subTest(sid=sid):
                row = self.rows[sid]
                frame = alfred.normalize_alfred_observations(
                    sid, [obs(raw_date, "2020-04-30")],
                    native_cadence=row["native_cadence"],
                    provider_frequency=row["provider_frequency"],
                    period_policy=row["period_policy"])
                self.assertEqual(frame.period_start.iloc[0], pd.Timestamp(start))
                self.assertEqual(frame.period_end.iloc[0], pd.Timestamp(end))
                self.assertEqual(frame.raw_realtime_end.iloc[0], "9999-12-31")

        for sid, bad_date, pattern in (("ICSA", "2020-01-06", "week_ending_saturday"),
                                       ("NFCI", "2020-01-04", "week_ending_friday"),
                                       ("GASREGW", "2020-01-07", "monday_point"),
                                       ("GDPC1", "2020-02-01", "quarterly")):
            row = self.rows[sid]
            with self.subTest(invalid=sid), self.assertRaisesRegex(ValueError, pattern):
                alfred.normalize_alfred_observations(
                    sid, [obs(bad_date, "2020-04-30")],
                    native_cadence=row["native_cadence"],
                    provider_frequency=row["provider_frequency"],
                    period_policy=row["period_policy"])

    def test_pagination_rejects_count_changes_incomplete_and_malformed_pages(self):
        scenarios = [
            ([{"count": 2, "observations": [obs("2020-01-01", "2020-02-10")]},
              {"count": 3, "observations": [obs("2020-02-01", "2020-03-10")]}],
             "changed during pagination"),
            ([{"count": 2, "observations": [obs("2020-01-01", "2020-02-10")]},
              {"count": 2, "observations": []}], "Incomplete"),
            ([{"count": "two", "observations": []}], "count"),
            ([{"count": 1, "observations": {}}], "malformed"),
            ([{"observations": []}], "missing count"),
            ([{"count": 0, "observations": [obs("2020-01-01", "2020-02-10")]}],
             "count mismatch"),
        ]
        for payloads, pattern in scenarios:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    self.run_fetch("CPIAUCSL", payloads)

    def test_invalid_dates_unsupported_cadence_and_withdrawals_fail_closed(self):
        row = self.rows["CPIAUCSL"]
        with self.assertRaisesRegex(ValueError, "realtime_end"):
            alfred.normalize_alfred_observations(
                "CPIAUCSL", [{"date": "2020-01-01", "realtime_start": "2020-02-10",
                              "value": "100"}],
                native_cadence=row["native_cadence"],
                provider_frequency=row["provider_frequency"],
                period_policy=row["period_policy"])
        with self.assertRaisesRegex(ValueError, "date"):
            alfred.normalize_alfred_observations(
                "CPIAUCSL", [obs("2020-13-01", "2020-02-10")],
                native_cadence=row["native_cadence"],
                provider_frequency=row["provider_frequency"],
                period_policy=row["period_policy"])
        with self.assertRaisesRegex(ValueError, "validity interval"):
            alfred.normalize_alfred_observations(
                "CPIAUCSL", [obs("2020-01-01", "2020-05-10", "100", "2020-05-09")],
                native_cadence=row["native_cadence"],
                provider_frequency=row["provider_frequency"],
                period_policy=row["period_policy"])

        bad = copy.deepcopy(row)
        bad["native_cadence"] = "A"
        with patch("abacus_alfred._read_fred_key", return_value="fixture"):
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31",
                                         declarations=[bad],
                                         transport=lambda *_args, **_kwargs:
                                         Response({"seriess": [{"frequency_short": "A"}]}))

        frame, _ = self.run_fetch("CPIAUCSL", [
            {"count": 2, "observations": [
                obs("2020-01-01", "2020-02-10", "100", "2020-05-09"),
                obs("2020-01-01", "2020-05-10", ".", "9999-12-31")]}
        ])
        self.assertEqual(frame.value.tolist(), [100.])
        self.assertTrue(events_asof(frame, "2020-05-11").empty)

    def test_retry_policy_is_bounded_and_sanitized(self):
        canary = "secret-canary"
        calls = []

        def timeout_transport(url, params, timeout):
            calls.append(params["api_key"])
            raise requests.exceptions.Timeout(f"https://fred.invalid?api_key={canary}")

        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            try:
                alfred.fred_get_json("series/observations", {"api_key": canary},
                                     transport=timeout_transport, retries=2)
            except RuntimeError as error:
                formatted = traceback.format_exc()
                self.assertIn("after 3 attempts", str(error))
                self.assertNotIn(canary, str(error))
                self.assertNotIn(canary, formatted)
            else:
                self.fail("Timeout failure was swallowed")
        self.assertEqual(calls, [canary, canary, canary])
        self.assertEqual(out.getvalue(), "")

        calls.clear()
        def runtime_transport(_url, params, _timeout):
            calls.append(params["api_key"])
            raise RuntimeError(canary)

        with self.assertRaises(RuntimeError):
            alfred.fred_get_json("series", {"api_key": canary},
                                 transport=runtime_transport, retries=2)
        self.assertEqual(calls, [canary])

        responses = [Response({}, 503), Response({}, 503), Response({"ok": True}, 200)]

        def http_transport(_url, _params, _timeout):
            return responses.pop(0)

        self.assertEqual(alfred.fred_get_json("series", {"api_key": canary},
                                              transport=http_transport, retries=2),
                         {"ok": True})


if __name__ == "__main__":
    unittest.main()
