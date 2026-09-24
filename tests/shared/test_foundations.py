"""Offline behavioral checks for the stdlib foundations and transport seams."""

from __future__ import annotations

import builtins
import io
import json
import os
import subprocess
import sys
import tempfile
import traceback
import unittest
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import NoReturn, assert_type, get_args
from unittest.mock import patch

from abacus_core.transport import (
    HTTPResponse,
    HTTPTransport,
    KeyProvider,
    QueryParams,
    RequestsTransport,
    ResponseData,
    TransportError,
    UTCClock,
)
from abacus_core.types import (
    Cadence,
    FetchOptions,
    JSONValueError,
    SelectionPurpose,
    SeriesId,
    as_json_value,
    as_series_id,
    canonical_date,
    decode_json,
)


class NumericProtocol:
    """A numeric-looking input whose conversion must never be attempted."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __float__(self) -> float:
        self.calls.append("float")
        return 1.0

    def __int__(self) -> int:
        self.calls.append("int")
        return 1

    def __index__(self) -> int:
        self.calls.append("index")
        return 1

    def __str__(self) -> str:
        self.calls.append("str")
        return "1"


class HostileObject:
    """Even asking for an apparent class or representation executes user code."""

    @property
    def __class__(self) -> NoReturn:
        raise RuntimeError("HOSTILE_CANARY")

    def __repr__(self) -> NoReturn:
        raise RuntimeError("HOSTILE_CANARY")


class OfflineTestCase(unittest.TestCase):
    """Fail on socket use, credential lookups and credential-file reads."""

    def setUp(self) -> None:
        self.attempts: list[str] = []
        stack = ExitStack()
        self.addCleanup(lambda: self.assertEqual(self.attempts, []))
        self.addCleanup(stack.close)

        def denied(*args: object, **kwargs: object) -> NoReturn:
            self.attempts.append("network")
            raise AssertionError("Network is forbidden in foundation tests.")

        for name in ("socket.socket.connect", "socket.socket.connect_ex", "socket.create_connection",
                     "socket.getaddrinfo", "http.client.HTTPConnection.connect"):
            stack.enter_context(patch(name, side_effect=denied))

        original_getitem = os._Environ.__getitem__

        def environment_getitem(environ: os._Environ[str], key: str) -> str:
            if any(part in key.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")):
                self.attempts.append("credential")
                raise AssertionError("Credential reads are forbidden in foundation tests.")
            return original_getitem(environ, key)

        stack.enter_context(patch.object(os._Environ, "__getitem__", environment_getitem))
        for module in (builtins, io):
            original_open = module.open

            def checked_open(file: object, *args: object, _open: Callable = original_open,
                             **kwargs: object) -> object:
                if isinstance(file, (str, bytes, os.PathLike)):
                    name = os.fsdecode(file).replace("\\", "/").rsplit("/", 1)[-1]
                    if name == ".netrc" or name == ".env" or name.startswith(".env."):
                        self.attempts.append("credential file")
                        raise AssertionError("Credential files are forbidden in foundation tests.")
                return _open(file, *args, **kwargs)

            stack.enter_context(patch.object(module, "open", checked_open))


def isolated_python(code: str, *, no_site: bool = False) -> subprocess.CompletedProcess[str]:
    """A fresh interpreter, empty inherited environment and unrelated cwd."""
    source = Path(__file__).resolve().parents[2] / "src"
    prelude = f"import sys\nsys.path.insert(0, {str(source)!r})\n"
    flags = ["-I", "-B"] + (["-S"] if no_site else [])
    with tempfile.TemporaryDirectory(prefix="abacus-s1b-test-") as directory:
        return subprocess.run(
            [sys.executable, *flags, "-c", prelude + code],
            cwd=directory, env={}, capture_output=True, text=True, timeout=30, check=False,
        )


class JSONFoundationTests(OfflineTestCase):
    def test_recursive_json_roundtrip_and_copy_ownership(self) -> None:
        source = {"rows": [{"value": 2.5, "missing": None}], "flags": [True, False], "name": "π", "n": 2}
        result = as_json_value(source)
        self.assertEqual(result, source)
        self.assertEqual(decode_json(json.dumps(source)), source)
        source["rows"][0]["value"] = 100
        self.assertEqual(result["rows"][0]["value"], 2.5)
        result["flags"].append(True)
        self.assertEqual(source["flags"], [True, False])

    def test_all_json_scalars_and_empty_containers(self) -> None:
        for item in (None, True, False, 0, -10, 2**100, 0.0, -1.25, "", [], {}):
            with self.subTest(kind=type(item).__name__):
                self.assertEqual(as_json_value(item), item)

    def test_utf8_bytes_are_decoded_explicitly_without_altering_the_body(self) -> None:
        body = ' {"label":"π", "value":"."} \n'.encode("utf-8")
        self.assertEqual(decode_json(body), {"label": "π", "value": "."})
        for invalid in (b'{"value":"\xff"}', b'\xff\xfe{\x00}\x00', b'\xef\xbb\xbf{}'):
            with self.assertRaises(JSONValueError):
                decode_json(invalid)

    def test_exact_type_checks_do_not_execute_hostile_class_or_repr_hooks(self) -> None:
        hostile = HostileObject()
        for value in (hostile, [hostile], {"nested": hostile}, {hostile: 1}):
            with self.assertRaises(JSONValueError):
                as_json_value(value)
        for validate in (as_series_id, canonical_date):
            with self.assertRaises(ValueError):
                validate(hostile)
        for field in ("timeout", "retries", "page_limit"):
            with self.assertRaises(ValueError):
                FetchOptions(**{field: hostile})

    def test_repeated_container_is_not_a_cycle_and_copies_are_independent(self) -> None:
        row = [1]
        result = as_json_value([row, row])
        result[0].append(2)
        self.assertEqual(result[1], [1])
        self.assertEqual(row, [1])

    def test_cycles_and_excessive_depth_are_rejected(self) -> None:
        circular_list: list[object] = []
        circular_list.append(circular_list)
        circular_dict: dict[str, object] = {}
        circular_dict["self"] = circular_dict
        deep: object = 0
        for _ in range(66):
            deep = [deep]
        for value in (circular_list, circular_dict, deep):
            with self.assertRaises(JSONValueError):
                as_json_value(value)

    def test_documented_json_depth_boundary_is_inclusive(self) -> None:
        data = "[" * 64 + "0" + "]" * 64
        self.assertEqual(decode_json(data), as_json_value(json.loads(data)))
        with self.assertRaises(JSONValueError):
            decode_json("[" + data + "]")

    def test_non_json_objects_keys_and_subclasses_are_rejected_without_coercion(self) -> None:
        class IntSubclass(int):
            pass

        class StringSubclass(str):
            pass

        class FloatSubclass(float):
            pass

        class ListSubclass(list):
            pass

        class DictSubclass(dict):
            pass

        numeric = NumericProtocol()
        values = (numeric, Decimal("1"), Fraction(1), IntSubclass(1), FloatSubclass(1),
                  StringSubclass("x"), ListSubclass(), DictSubclass(), (1,), {1}, b"{}",
                  {1: "x"}, {StringSubclass("key"): 1}, date(2024, 1, 1))
        for number, value in enumerate(values):
            with self.subTest(case=number), self.assertRaises(JSONValueError):
                as_json_value(value)
        self.assertEqual(numeric.calls, [])

    def test_nonfinite_python_values_are_rejected_at_any_depth(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            for payload in (value, {"value": value}, [{"value": value}]):
                with self.assertRaises(JSONValueError):
                    as_json_value(payload)

    def test_public_decoder_rejects_duplicate_keys_and_numeric_overflow(self) -> None:
        texts = ('{"a":1,"a":2}', '{"x":{"a":1,"\\u0061":2}}',
                 '{"x":NaN}', '[Infinity]', '-Infinity', '1e400', '-1e400',
                 '{"x":[1e309]}', '9' * 5000)
        for number, text in enumerate(texts):
            with self.subTest(case=number), self.assertRaises(JSONValueError):
                decode_json(text)

    def test_parser_errors_retain_no_source_document_or_exception_context(self) -> None:
        marker = "https://user:SECRET_CANARY@host/?api_key=SECRET_CANARY"
        for text in (marker, '{"' + marker + '":NaN}', '{"' + marker + '":1,"' + marker + '":2}',
                     '[' * 2000, b'\xff', 123):
            try:
                decode_json(text)
            except JSONValueError as error:
                self.assertNotIn(marker, "".join(traceback.format_exception(error)))
                self.assertNotIn("SECRET_CANARY", repr((error.args, vars(error))))
                self.assertIsNone(error.__context__)
                self.assertIsNone(error.__cause__)
            else:
                self.fail("Invalid JSON was accepted.")

    def test_json_error_formatting_suppresses_an_active_caller_exception(self) -> None:
        marker = "CALLER_CANARY"
        try:
            raise RuntimeError(marker)
        except RuntimeError:
            try:
                decode_json('{"bad":NaN}')
            except JSONValueError as error:
                formatted = "".join(traceback.format_exception(error))
                self.assertNotIn(marker, formatted)
                self.assertTrue(error.__suppress_context__)
            else:
                self.fail("Invalid JSON was accepted.")


class DomainFoundationTests(OfflineTestCase):
    def test_literals_follow_the_existing_registry(self) -> None:
        self.assertEqual(set(get_args(Cadence.__value__)), {"M", "D", "W", "Q"})
        self.assertEqual(set(get_args(SelectionPurpose.__value__)), {"model_v1", "cadence_probes"})

    def test_provider_ids_are_checked_without_normalization(self) -> None:
        for value in ("CPIAUCSL", "DCOILWTICO", "A_1", "A" * 64):
            self.assertEqual(assert_type(as_series_id(value), SeriesId), value)
        for value in (False, 1, None, [], "", "cpiaucsl", " CPIAUCSL", "1CPI", "A" * 65, "A/B"):
            with self.assertRaises(ValueError):
                as_series_id(value)

    def test_calendar_dates_preserve_leap_days_and_open_bounds(self) -> None:
        for value in ("0001-01-01", "1776-07-04", "2000-02-29", "2024-02-29", "9999-12-31"):
            self.assertEqual(canonical_date(value), value)
        for value in ("0000-01-01", "1900-02-29", "2023-02-29", "2024-04-31", "2024-13-01",
                      "2024-2-01", "20240201", "2024-W09-4", "2024-01-01T00:00:00", 20240101,
                      None, date(2024, 1, 1)):
            with self.assertRaises(ValueError):
                canonical_date(value)

    def test_options_defaults_extremes_and_immutability(self) -> None:
        self.assertEqual(FetchOptions(), FetchOptions(timeout=30.0, retries=2, page_limit=100000))
        self.assertEqual(FetchOptions(timeout=120, retries=5, page_limit=1).timeout, 120.0)
        self.assertEqual(FetchOptions(timeout=0.001, retries=0, page_limit=100000).retries, 0)
        with self.assertRaises(FrozenInstanceError):
            FetchOptions().retries = 3

    def test_options_reject_bool_nonfinite_protocols_and_out_of_range_values(self) -> None:
        numeric = NumericProtocol()
        cases = {
            "timeout": [True, False, 0, -1, 120.001, 10**1000, float("nan"), float("inf"),
                        -float("inf"), "30", numeric, Decimal("1"), Fraction(1)],
            "retries": [True, False, -1, 6, 1.0, "1", numeric],
            "page_limit": [True, False, 0, -1, 100001, 1.0, "1", numeric],
        }
        for field, values in cases.items():
            for number, value in enumerate(values):
                with self.subTest(field=field, case=number), self.assertRaises(ValueError):
                    FetchOptions(**{field: value})
        self.assertEqual(numeric.calls, [])


@dataclass(frozen=True)
class AlternativeResponse:
    status_code: int
    content: bytes


class AlternativeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, QueryParams, float]] = []

    def get(self, url: str, *, params: QueryParams, timeout: float) -> HTTPResponse:
        self.calls.append((url, dict(params), timeout))
        return AlternativeResponse(200, b'{"observations":[{"value":"100.0"}]}')


def injected_probe(transport: HTTPTransport, key: KeyProvider, clock: UTCClock) -> tuple[object, datetime]:
    response = transport.get("https://example.invalid/fred/series/observations",
                             params={"series_id": "CPIAUCSL", "api_key": key()}, timeout=30.0)
    return decode_json(response.content), clock()


class TransportTests(OfflineTestCase):
    def test_alternative_response_transport_key_and_clock_implementations(self) -> None:
        transport = AlternativeTransport()
        retrieval = datetime(2026, 9, 12, 12, 30, tzinfo=timezone.utc)
        calls: list[str] = []

        def key() -> str:
            calls.append("key")
            return "fixture-only"

        def clock() -> datetime:
            calls.append("clock")
            return retrieval

        payload, actual_time = injected_probe(transport, key, clock)
        self.assertEqual(payload, {"observations": [{"value": "100.0"}]})
        self.assertIs(actual_time, retrieval)
        self.assertEqual(calls, ["key", "clock"])
        self.assertEqual(transport.calls[0][1], {"series_id": "CPIAUCSL", "api_key": "fixture-only"})
        self.assertEqual(len(transport.calls), 1)

    def test_response_snapshot_validates_status_and_body(self) -> None:
        response = ResponseData(503, b"busy")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.content, b"busy")
        with self.assertRaises(FrozenInstanceError):
            response.status_code = 200
        for status in (True, None, "200", 200.0, 99, 600):
            with self.assertRaises(ValueError):
                ResponseData(status, b"body")
        with self.assertRaises(ValueError):
            ResponseData(200, "body")

    def test_requests_adapter_detaches_response_and_preserves_http_status(self) -> None:
        import requests

        response = requests.Response()
        response.status_code = 429
        raw_bytes = b' {"value":".", "label":"\\u03c0"} \n'
        response._content = raw_bytes
        response.url = "https://user:fixture-only@example.invalid"
        with patch("requests.get", return_value=response) as get:
            result = RequestsTransport().get("https://example.invalid", params={"limit": 1}, timeout=5)
        get.assert_called_once_with("https://example.invalid", params={"limit": 1}, timeout=5.0)
        response._content = b"changed"
        self.assertEqual(result, ResponseData(429, raw_bytes))
        self.assertEqual(decode_json(result.content), {"value": ".", "label": "π"})
        self.assertFalse(hasattr(result, "url"))
        self.assertFalse(hasattr(result, "request"))

    def test_requests_adapter_rejects_bad_options_before_request(self) -> None:
        with patch("requests.get") as get, self.assertRaises(ValueError):
            RequestsTransport().get("https://example.invalid", params={}, timeout=True)
        get.assert_not_called()

    def test_requests_failures_are_sanitized_and_classified_without_retry(self) -> None:
        import requests

        marker = "https://user:TRANSPORT_CANARY@host/?api_key=TRANSPORT_CANARY"
        failures = ((requests.exceptions.Timeout, True), (requests.exceptions.ConnectionError, True),
                    (requests.exceptions.InvalidURL, False), (requests.exceptions.HTTPError, False),
                    (RuntimeError, False), (ValueError, False))
        params = {"api_key": "TRANSPORT_CANARY"}
        for error_type, retryable in failures:
            with self.subTest(error=error_type.__name__):
                with patch("requests.get", side_effect=error_type(marker)) as get:
                    try:
                        RequestsTransport().get(marker, params=params, timeout=1)
                    except TransportError as error:
                        self.assertEqual(error.retryable, retryable)
                        self.assertNotIn("TRANSPORT_CANARY", "".join(traceback.format_exception(error)))
                        self.assertNotIn("TRANSPORT_CANARY", repr((error.args, vars(error))))
                        self.assertIsNone(error.__context__)
                        self.assertIsNone(error.__cause__)
                    else:
                        self.fail("A transport failure was accepted.")
                self.assertEqual(get.call_count, 1)


class ImportBoundaryTests(OfflineTestCase):
    def test_types_and_transport_import_without_site_packages_or_side_effects(self) -> None:
        result = isolated_python('''
import builtins, os, socket
attempts = []
original_import = builtins.__import__
blocked = {"requests", "pydantic", "numpy", "pandas", "torch", "torch_geometric", "xgboost",
           "streamlit", "plotly", "google", "dotenv", "statsmodels"}
def import_guard(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        attempts.append("optional import")
        raise AssertionError("Forbidden optional import")
    return original_import(name, *args, **kwargs)
def deny(*args, **kwargs):
    attempts.append("side effect")
    raise AssertionError("Forbidden side effect")
def audit(event, args):
    if event.startswith("socket."):
        deny()
    if event == "open" and isinstance(args[0], str):
        name = args[0].rsplit("/", 1)[-1]
        if name == ".netrc" or name == ".env" or name.startswith(".env."):
            deny()
builtins.__import__ = import_guard
os._Environ.__getitem__ = deny
os._Environ.__iter__ = deny
sys.addaudithook(audit)
from abacus_core.types import FetchOptions, decode_json
from abacus_core.transport import RequestsTransport
assert FetchOptions().timeout == 30.0
assert decode_json('{"value":"."}') == {"value":"."}
RequestsTransport()
assert not (blocked & set(sys.modules))
assert attempts == []
print("inert stdlib imports passed")
''', no_site=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("inert stdlib imports passed", result.stdout)

    def test_optional_dependency_absence_is_visible_only_when_requested(self) -> None:
        result = isolated_python('''
import traceback
import abacus_core.types, abacus_core.transport
for operation, guidance in (
    (lambda: __import__("abacus_core.contracts"), "abacus-core[validation]"),
    (lambda: abacus_core.transport.RequestsTransport().get("fixture", params={}, timeout=1), "requests==2.32.5"),
):
    try:
        operation()
    except ImportError as error:
        assert guidance in str(error)
        assert error.__context__ is None
        assert error.__cause__ is None
    else:
        raise AssertionError("Missing dependency was hidden")
assert "pydantic" not in sys.modules
print("optional dependency guidance passed")
''', no_site=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("optional dependency guidance passed", result.stdout)

    def test_transitive_import_failure_is_not_reported_as_a_missing_optional_extra(self) -> None:
        result = isolated_python('''
import builtins
original_import = builtins.__import__
def import_guard(name, *args, **kwargs):
    if name in {"pydantic", "requests"}:
        raise ModuleNotFoundError("Transitive dependency is broken", name="broken_transitive")
    return original_import(name, *args, **kwargs)
builtins.__import__ = import_guard
from abacus_core.transport import RequestsTransport
for operation in (lambda: __import__("abacus_core.contracts"),
                  lambda: RequestsTransport().get("fixture", params={}, timeout=1)):
    try:
        operation()
    except ModuleNotFoundError as error:
        assert error.name == "broken_transitive"
    else:
        raise AssertionError("Broken dependency was hidden")
''', no_site=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
