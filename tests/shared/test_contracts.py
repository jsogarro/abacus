"""Strict envelopes, ownership and deterministic secret-safe boundary errors."""

from __future__ import annotations

import json
import traceback
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from typing import NoReturn, assert_type, get_args
from unittest.mock import patch

from abacus_core import contracts
from abacus_core.contracts import AcquisitionRequestV1, AcquisitionRequestV2, ArchiveManifestV1, ContractValidationError
from abacus_core.types import (
    AcquisitionPurpose,
    CompanionPurpose,
    FetchOptions,
    SelectionPurpose,
    SeriesId,
)
from test_foundations import HostileObject, NumericProtocol, OfflineTestCase, isolated_python


def request_payload() -> dict[str, object]:
    return {
        "series_ids": ["CPIAUCSL", "UNRATE"],
        "observation_start": "2024-02-29",
        "observation_end": "2024-03-31",
    }


def manifest_payload() -> dict[str, object]:
    return {
        "request": request_payload(),
        "retrieved_at_utc": "2026-09-12T12:30:45Z",
        "raw_observation_count": 4,
    }


class ContractTests(OfflineTestCase):
    def test_purpose_aliases_preserve_selection_and_add_companion(self) -> None:
        self.assertEqual(get_args(SelectionPurpose.__value__), ("model_v1", "cadence_probes"))
        self.assertIn("qualification_companions", get_args(CompanionPurpose.__value__))
        self.assertIn(CompanionPurpose, get_args(AcquisitionPurpose.__value__))

    def assert_safe_rejection(
        self, constructor: type[AcquisitionRequestV1] | type[AcquisitionRequestV2] | type[ArchiveManifestV1],
        payload: object, *, json_text: bool = False,
    ) -> None:
        try:
            if json_text:
                constructor.from_json(payload)
            else:
                constructor(payload)
        except ContractValidationError as error:
            expected = "Invalid acquisition or archive contract."
            self.assertEqual(str(error), expected)
            self.assertEqual(error.args, (expected,))
            self.assertEqual(error.errors(), [{"type": "invalid_contract", "loc": (), "msg": expected}])
            self.assertEqual(vars(error), {})
            self.assertIsNone(error.__context__)
            self.assertIsNone(error.__cause__)
            formatted = "".join(traceback.format_exception(error))
            self.assertNotIn("CONTRACT_CANARY", formatted)
            self.assertNotIn("HOSTILE_CANARY", formatted)
            self.assertNotIn("https://user:", formatted)
            self.assertNotIn("pydantic_core._pydantic_core.ValidationError", formatted)
            details = error.errors()
            details[0]["msg"] = "changed"
            self.assertEqual(error.errors()[0]["msg"], expected)
        else:
            self.fail("Invalid contract was accepted.")

    def test_request_defaults_and_typed_properties_roundtrip(self) -> None:
        request = AcquisitionRequestV1(request_payload())
        self.assertEqual(request.schema_id, "abacus-acquisition-request-v1")
        self.assertEqual(request.provider, "ALFRED")
        self.assertEqual(request.purpose, "model_v1")
        self.assertEqual(assert_type(request.series_ids, tuple[SeriesId, ...]), ("CPIAUCSL", "UNRATE"))
        self.assertEqual(request.observation_start, "2024-02-29")
        self.assertEqual(request.observation_end, "2024-03-31")
        self.assertEqual(request.realtime_start, "1776-07-04")
        self.assertEqual(request.realtime_end, "9999-12-31")
        self.assertEqual(assert_type(request.options, FetchOptions), FetchOptions())
        self.assertEqual(AcquisitionRequestV1.from_json(request.to_json()), request)
        self.assertEqual(AcquisitionRequestV1.from_json(request.to_json().encode("utf-8")), request)
        self.assertEqual(AcquisitionRequestV1(request.to_dict()), request)
        self.assertEqual(request.to_dict()["options"], {"timeout": 30.0, "retries": 2, "page_limit": 100000})

    def test_companion_successor_roundtrip_and_typed_properties(self) -> None:
        data = request_payload() | {"purpose": "qualification_companions"}
        request = AcquisitionRequestV2(data)
        self.assertEqual(request.schema_id, "abacus-acquisition-request-v2")
        self.assertEqual(request.provider, "ALFRED")
        self.assertEqual(assert_type(request.purpose, AcquisitionPurpose), "qualification_companions")
        self.assertEqual(assert_type(request.series_ids, tuple[SeriesId, ...]), ("CPIAUCSL", "UNRATE"))
        self.assertEqual(request.observation_start, "2024-02-29")
        self.assertEqual(request.observation_end, "2024-03-31")
        self.assertEqual(request.realtime_start, "1776-07-04")
        self.assertEqual(request.realtime_end, "9999-12-31")
        self.assertEqual(assert_type(request.options, FetchOptions), FetchOptions())
        self.assertEqual(AcquisitionRequestV2.from_json(request.to_json()), request)
        self.assertEqual(AcquisitionRequestV2.from_json(request.to_json().encode("utf-8")), request)
        self.assertEqual(AcquisitionRequestV2(request.to_dict()), request)

    def test_successor_scope_and_legacy_purpose_rejections_are_safe(self) -> None:
        companion = request_payload() | {"purpose": "qualification_companions"}
        self.assert_safe_rejection(AcquisitionRequestV1, companion)
        self.assert_safe_rejection(AcquisitionRequestV1, json.dumps(companion), json_text=True)
        for purpose in ("model_v1", "cadence_probes", "unknown", 1, None):
            self.assert_safe_rejection(AcquisitionRequestV2, companion | {"purpose": purpose})
        for bounds in (
            {"realtime_start": "2020-01-01"},
            {"realtime_end": "2024-01-01"},
            {"realtime_start": "2024-01-01", "realtime_end": "2025-01-01"},
        ):
            self.assert_safe_rejection(AcquisitionRequestV2, companion | bounds)

    def test_successor_rejects_provider_identifiers_dates_and_options(self) -> None:
        companion = request_payload() | {"purpose": "qualification_companions"}
        for provider in ("FRED", "fred", "synthetic", True):
            self.assert_safe_rejection(AcquisitionRequestV2, companion | {"provider": provider})
        for identifiers in ([], "CPIAUCSL", [1], [True], ["cpiaucsl"], ["CPIAUCSL", "CPIAUCSL"]):
            self.assert_safe_rejection(AcquisitionRequestV2, companion | {"series_ids": identifiers})
        for field, value in (
            ("observation_start", "20240229"),
            ("observation_end", "2024-04-31"),
            ("realtime_start", "2024-1-01"),
            ("realtime_end", True),
            ("options", {"retries": "1"}),
            ("options", {"timeout": 0}),
            ("options", {"page_limit": 100001}),
        ):
            self.assert_safe_rejection(AcquisitionRequestV2, companion | {field: value})

    def test_explicit_purpose_options_and_vintage_scope_roundtrip(self) -> None:
        data = request_payload() | {
            "purpose": "cadence_probes", "series_ids": ["DCOILWTICO", "ICSA", "GDPC1"],
            "realtime_start": "2020-02-29", "realtime_end": "2024-01-01",
            "options": {"timeout": 120, "retries": 0, "page_limit": 1},
        }
        request = AcquisitionRequestV1(data)
        self.assertEqual(request.purpose, "cadence_probes")
        self.assertEqual(request.options, FetchOptions(timeout=120.0, retries=0, page_limit=1))
        self.assertEqual(request.realtime_start, "2020-02-29")
        self.assertEqual(request.realtime_end, "2024-01-01")
        self.assertEqual(request, AcquisitionRequestV1.from_json(json.dumps(data)))

    def test_manifest_roundtrip_distinguishes_retrieval_and_raw_vintage_bounds(self) -> None:
        manifest = ArchiveManifestV1(manifest_payload())
        self.assertEqual(manifest.schema_id, "abacus-archive-manifest-v1")
        self.assertEqual(manifest.request, AcquisitionRequestV1(request_payload()))
        self.assertEqual(manifest.retrieved_at_utc, datetime(2026, 9, 12, 12, 30, 45, tzinfo=timezone.utc))
        self.assertIs(manifest.retrieved_at_utc.tzinfo, timezone.utc)
        self.assertEqual(manifest.raw_observation_count, 4)
        self.assertEqual(manifest.availability_convention, "alfred_realtime_start_next_day_utc")
        self.assertEqual(manifest.request.realtime_end, "9999-12-31")
        self.assertEqual(ArchiveManifestV1.from_json(manifest.to_json()), manifest)
        self.assertEqual(ArchiveManifestV1(manifest.to_dict()), manifest)
        self.assertEqual(set(manifest.to_dict()), {"schema_id", "request", "retrieved_at_utc",
                                                 "raw_observation_count", "availability_convention"})

    def test_frozen_records_and_nested_policy_cannot_be_modified(self) -> None:
        manifest = ArchiveManifestV1(manifest_payload())
        for instance, field, value in (
            (manifest, "availability_convention", "latest"),
            (manifest, "request", AcquisitionRequestV1(request_payload())),
            (manifest.request, "purpose", "changed"),
            (manifest.request.options, "retries", 5),
        ):
            with self.subTest(field=field), self.assertRaises(FrozenInstanceError):
                setattr(instance, field, value)
        with self.assertRaises(ValueError):
            replace(manifest.request.options, retries=True)

    def test_payload_and_export_mutation_do_not_change_the_snapshot(self) -> None:
        data = manifest_payload()
        data["request"]["options"] = {"retries": 0}
        manifest = ArchiveManifestV1(data)
        before = manifest.to_json()
        data["request"]["series_ids"].append("ICSA")
        data["request"]["options"]["retries"] = 5
        exported = manifest.to_dict()
        exported["request"]["series_ids"].append("GDPC1")
        exported["request"]["options"]["retries"] = 4
        self.assertEqual(manifest.to_json(), before)
        self.assertEqual(manifest.request.options.retries, 0)

    def test_public_surface_has_no_unchecked_pydantic_construction_or_update(self) -> None:
        for envelope in (AcquisitionRequestV1(request_payload()),
                         AcquisitionRequestV2(request_payload() | {"purpose": "qualification_companions"}),
                         ArchiveManifestV1(manifest_payload())):
            for method in ("model_validate", "model_validate_json", "model_construct", "model_copy",
                           "parse_obj", "parse_raw", "construct", "copy"):
                self.assertFalse(hasattr(envelope, method), method)

    def test_json_and_python_entrypoints_have_the_same_strictness(self) -> None:
        for invalid in (request_payload() | {"options": {"retries": "1"}},
                        request_payload() | {"observation_start": "20240229"},
                        request_payload() | {"series_ids": [1]},
                        request_payload() | {"purpose": 1}):
            self.assert_safe_rejection(AcquisitionRequestV1, invalid)
            self.assert_safe_rejection(AcquisitionRequestV1, json.dumps(invalid), json_text=True)
        for value in (None, True, [], "{}", 42, (), {1: "value"}):
            self.assert_safe_rejection(AcquisitionRequestV1, value)
            self.assert_safe_rejection(ArchiveManifestV1, value)

    def test_required_fields_and_explicit_nulls_are_not_defaults(self) -> None:
        for constructor, payload in ((AcquisitionRequestV1, request_payload()),
                                     (ArchiveManifestV1, manifest_payload())):
            for field in payload:
                missing = payload.copy()
                del missing[field]
                self.assert_safe_rejection(constructor, missing)
                self.assert_safe_rejection(constructor, payload | {field: None})
        for field in ("schema_id", "provider", "purpose", "realtime_start", "realtime_end", "options"):
            self.assert_safe_rejection(AcquisitionRequestV1, request_payload() | {field: None})

    def test_unknown_fields_are_forbidden_recursively_and_never_echoed(self) -> None:
        key = "https://user:CONTRACT_CANARY@host/?api_key=CONTRACT_CANARY"
        value = {key: [{"arbitrary": "CONTRACT_CANARY"}]}
        cases = (
            (AcquisitionRequestV1, request_payload() | {key: value}),
            (AcquisitionRequestV1, request_payload() | {"options": {key: value}}),
            (ArchiveManifestV1, manifest_payload() | {key: value}),
            (ArchiveManifestV1, manifest_payload() | {"request": request_payload() | {key: value}}),
            (ArchiveManifestV1, manifest_payload() | {"request": request_payload() | {"options": {key: value}}}),
        )
        for constructor, payload in cases:
            self.assert_safe_rejection(constructor, payload)
            self.assert_safe_rejection(constructor, json.dumps(payload), json_text=True)

    def test_new_schema_ids_and_provider_are_explicit(self) -> None:
        for value in ("v1", "v2", "abacus-macro-data-contract-v1", 1, False):
            self.assert_safe_rejection(AcquisitionRequestV1, request_payload() | {"schema_id": value})
            self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {"schema_id": value})
        for value in ("FRED", "fred", "synthetic", True):
            self.assert_safe_rejection(AcquisitionRequestV1, request_payload() | {"provider": value})

    def test_identifiers_are_exact_strings_nonempty_and_unique(self) -> None:
        numeric = NumericProtocol()
        for identifiers in ([], "CPIAUCSL", ("CPIAUCSL",), [1], [True], [None], [numeric],
                            [" CPIAUCSL"], ["cpiaucsl"], ["CPIAUCSL", "CPIAUCSL"], ["A" * 65]):
            self.assert_safe_rejection(AcquisitionRequestV1, request_payload() | {"series_ids": identifiers})
        self.assertEqual(numeric.calls, [])

    def test_options_reject_boolean_numeric_protocol_and_out_of_range_inputs(self) -> None:
        numeric = NumericProtocol()
        fields = {
            "timeout": [True, False, "30", Decimal("1"), Fraction(1), numeric,
                        0, -1, 120.1, float("nan"), float("inf"), 10**1000],
            "retries": [True, False, "1", 1.0, -1, 6, numeric],
            "page_limit": [True, False, "100", 100.0, 0, 100001, numeric],
        }
        for field, values in fields.items():
            for number, value in enumerate(values):
                with self.subTest(field=field, case=number):
                    self.assert_safe_rejection(AcquisitionRequestV1,
                                               request_payload() | {"options": {field: value}})
        self.assertEqual(numeric.calls, [])

    def test_manifest_count_is_an_exact_nonnegative_integer(self) -> None:
        for value in (0, 1, 10**6):
            self.assertEqual(ArchiveManifestV1(manifest_payload() | {"raw_observation_count": value}).raw_observation_count, value)
        numeric = NumericProtocol()
        for value in (True, False, "1", 1.0, -1, float("nan"), float("inf"), numeric):
            self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {"raw_observation_count": value})
        self.assertEqual(numeric.calls, [])

    def test_dates_reject_malformed_leap_and_reversed_bounds(self) -> None:
        for field in ("observation_start", "observation_end", "realtime_start", "realtime_end"):
            for value in ("2023-02-29", "1900-02-29", "2024-04-31", "2024-1-01", "20240101",
                          "2024-W09-4", "2024-01-01T00:00:00Z", "0000-01-01", 20240101, True):
                self.assert_safe_rejection(AcquisitionRequestV1, request_payload() | {field: value})
        for bounds in ({"observation_start": "2024-04-01"}, {"realtime_start": "2026-01-01", "realtime_end": "2025-12-31"}):
            self.assert_safe_rejection(AcquisitionRequestV1, request_payload() | bounds)
        for value in ("0001-01-01", "2000-02-29", "2024-02-29", "9999-12-31"):
            request = AcquisitionRequestV1(request_payload() | {"observation_start": value, "observation_end": value})
            self.assertEqual(request.observation_start, value)
            self.assertEqual(request.observation_end, value)

    def test_retrieval_requires_valid_aware_utc_text_without_date_coercion(self) -> None:
        for value in ("2026-09-12T12:30:45Z", "2026-09-12T12:30:45+00:00", "2024-02-29T23:59:59.123456Z"):
            manifest = ArchiveManifestV1(manifest_payload() | {"retrieved_at_utc": value})
            self.assertIs(manifest.retrieved_at_utc.tzinfo, timezone.utc)
            self.assertEqual(ArchiveManifestV1.from_json(manifest.to_json()), manifest)
        invalid = ("2026-09-12", "2026-09-12T12:30:45", "2026-09-12T12:30:45-04:00",
                   "2026-09-12T12:30:45-00:00", "2026-09-12 12:30:45Z", "2026-09-12T24:00:00Z",
                   "2026-09-12T12:30:60Z", "2023-02-29T00:00:00Z", "2026-09-12T12:30:45.1234567Z",
                   0, True, datetime(2026, 9, 12), datetime(2026, 9, 12, tzinfo=timezone.utc))
        for value in invalid:
            self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {"retrieved_at_utc": value})

    def test_nested_invalid_values_and_unknown_keys_have_identical_safe_errors(self) -> None:
        marker = "https://user:CONTRACT_CANARY@host/?api_key=CONTRACT_CANARY"
        bad_values = [marker, {marker: [{"secret": marker}]}, [marker], True, None]
        for value in bad_values:
            for payload in (request_payload() | {"observation_start": value},
                            request_payload() | {"options": {"timeout": value}},
                            request_payload() | {"series_ids": [value]}):
                self.assert_safe_rejection(AcquisitionRequestV1, payload)
                self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {"request": payload})
        self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {"retrieved_at_utc": marker})

    def test_nonfinite_and_duplicate_json_are_rejected_before_model_validation(self) -> None:
        marker = "https://user:CONTRACT_CANARY@host/?api_key=CONTRACT_CANARY"
        for constructor in (AcquisitionRequestV1, ArchiveManifestV1):
            for text in ('{"schema_id":1,"schema_id":2}', '{"nested":{"x":1,"x":2}}',
                         '{"' + marker + '":0,"' + marker + '":1}', '{"x":NaN}', '{"x":Infinity}',
                         '{"x":-Infinity}', '{"x":1e400}', '{"x":-1e400}', marker, '[' * 2000, b'\xff', 123):
                self.assert_safe_rejection(constructor, text, json_text=True)

    def test_contract_error_formatting_suppresses_an_active_caller_exception(self) -> None:
        marker = "CALLER_CANARY"
        try:
            raise RuntimeError(marker)
        except RuntimeError:
            try:
                AcquisitionRequestV1(request_payload() | {"series_ids": [True]})
            except ContractValidationError as error:
                self.assertNotIn(marker, "".join(traceback.format_exception(error)))
                self.assertNotIn(marker, repr(error.errors()))
                self.assertTrue(error.__suppress_context__)
            else:
                self.fail("Invalid contract was accepted.")

    def test_python_cycles_and_hostile_containers_are_safe(self) -> None:
        cyclic: dict[str, object] = {}
        cyclic["request"] = cyclic

        class HostileMapping(dict):
            def items(self) -> NoReturn:
                raise AssertionError("User-defined iteration was invoked.")

        hostile = HostileObject()
        for value in (cyclic, HostileMapping(request_payload()), {NumericProtocol(): 1}, hostile,
                      request_payload() | {"options": {"timeout": hostile}}, {hostile: 1}):
            self.assert_safe_rejection(AcquisitionRequestV1, value)

    def test_envelopes_cannot_add_qualification_or_change_availability_policy(self) -> None:
        for field in ("known_at", "original_release", "qualified", "final_primary_target_approved", "horizon"):
            self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {field: True})
        for value in ("latest", "original_release", "unrecorded", True):
            self.assert_safe_rejection(ArchiveManifestV1, manifest_payload() | {"availability_convention": value})

    def test_corrupted_defaults_fail_through_the_public_boundary(self) -> None:
        # Mutate defaults in memory to prove omitted fields still receive validation.
        cases = (
            (contracts._FetchOptions, "timeout", True, AcquisitionRequestV1, request_payload()),
            (contracts._AcquisitionRequest, "realtime_end", "2023-02-29", AcquisitionRequestV1, request_payload()),
            (contracts._ArchiveManifest, "availability_convention", "CONTRACT_CANARY", ArchiveManifestV1, manifest_payload()),
        )
        for model, field, value, constructor, payload in cases:
            try:
                with patch.object(model.model_fields[field], "default", value):
                    model.model_rebuild(force=True)
                    self.assert_safe_rejection(constructor, payload)
            finally:
                model.model_rebuild(force=True)

    def test_contract_import_and_construction_need_no_model_stack_keys_or_network(self) -> None:
        result = isolated_python('''
import builtins, os
attempts = []
original_import = builtins.__import__
blocked = {"requests", "numpy", "pandas", "torch", "torch_geometric", "xgboost", "streamlit",
           "plotly", "google", "dotenv", "statsmodels"}
def import_guard(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        attempts.append("import")
        raise AssertionError("Model or operational dependency imported")
    return original_import(name, *args, **kwargs)
original_getitem = os._Environ.__getitem__
def getitem(environ, key):
    if any(part in key.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")):
        attempts.append("credential")
        raise AssertionError("Credential read")
    return original_getitem(environ, key)
def audit(event, args):
    if event.startswith("socket."):
        attempts.append("network")
        raise AssertionError("Network attempt")
    if event == "open" and isinstance(args[0], str):
        name = args[0].rsplit("/", 1)[-1]
        if name == ".netrc" or name == ".env" or name.startswith(".env."):
            attempts.append("file")
            raise AssertionError("Credential-file read")
builtins.__import__ = import_guard
os._Environ.__getitem__ = getitem
sys.addaudithook(audit)
from abacus_core.contracts import AcquisitionRequestV1
request = AcquisitionRequestV1({"series_ids":["CPIAUCSL"], "observation_start":"2024-01-01", "observation_end":"2024-02-29"})
assert request.realtime_end == "9999-12-31"
assert attempts == []
assert not (blocked & set(sys.modules))
print("contract imports passed")
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("contract imports passed", result.stdout)
