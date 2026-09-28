"""Series declaration behavior, explicit resources and isolated installed imports.

Fixtures use the public project declarations with synthetic evidence text. No
private reference source is needed to run these regression tests.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from abacus_core.series import (
    CompanionSelectionPolicy,
    SeriesConfigError,
    SeriesContract,
    canonical_config_digest,
    load_series_config,
    selected_companion_series,
    selected_series,
    validate_series_config,
)

ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = ROOT / "resources/history/dm1-v1"
DIGEST = "6a360d041afab1561dcfd25e159ae856f2e1cab1a4df5c7e0ea8b1a1b196c87e"
CONFIG_HASHES = {
    "alfred_series.json": "fba3b57245545917162f07ed1090f262cc7cf39121c8cf2c650ac207a3d82663",
    "macro_data_contract.json": "dba329048d462ac2ceffd6129ce3be0ad2fbc17033bdffd14974f3869daaabc7",
}


def fixture():
    registry = json.loads((LEGACY_ROOT / "config/alfred_series.json").read_text(encoding="utf-8"))
    contract = json.loads((LEGACY_ROOT / "config/macro_data_contract.json").read_text(encoding="utf-8"))
    lines = {name: [] for name in registry["evidence_documents"]}
    for row in registry["series"]:
        for reference in row["evidence"]:
            lines[reference["document"]].append(
                f"{reference['locator']} | {row['id']} | synthetic offline evidence"
            )
    for item in contract["excluded_inputs"]:
        reference = item["evidence"]
        lines[reference["document"]].append(f"{reference['locator']} | synthetic exclusion evidence")
    return registry, contract, {name: "\n".join(text) for name, text in lines.items()}


def write_resources(root, registry, contract, documents=None):
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config/alfred_series.json").write_text(json.dumps(registry), encoding="utf-8")
    (root / "config/macro_data_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    if documents is not None:
        for name, text in documents.items():
            path = root / registry["evidence_documents"][name]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def invalid_edits(registry):
    """Explicit rejected declarations and their stable diagnostics."""
    rows = {row["id"]: i for i, row in enumerate(registry["series"])}
    cases = [
        (("registry", "schema"), "future", "Unsupported registry schema"),
        (("registry", "series"), None, "Catalog must contain 30–50 candidates"),
        (("registry", "series"), registry["series"][:29], "Catalog must contain 30–50 candidates"),
        (("registry", "series"), registry["series"] * 2, "Catalog must contain 30–50 candidates"),
        (("registry", "series", 0), [], "series: expected an object"),
        (("registry", "period_policies"), {}, "period_policies: missing or unknown fields"),
        (("registry", "period_policies", "calendar_month", "end"), "previous_row",
         "period_policies.calendar_month: unsupported policy"),
        (("registry", "evidence_documents"), [], "evidence_documents: expected an object"),
        (("registry", "evidence_documents", "combined"), 4, "evidence path: expected nonempty text"),
        (("contract", "schema"), "future", "Unsupported contract schema"),
        (("contract", "workflow", "wrds_enabled"), 0, "workflow: unsupported policy"),
        (("contract", "workflow", "latest_vintage_fallback"), True, "workflow: unsupported policy"),
        (("contract", "monthly_grid", "cadence"), "Q", "monthly_grid: unsupported policy"),
        (("contract", "selection", "purpose"), " ", "selection.purpose: expected nonempty text"),
        (("contract", "selection", "model_v1"), None, "selection.model_v1: expected a list"),
        (("contract", "selection", "model_v1"), [], "selection.model_v1: empty list"),
        (("contract", "selection", "model_v1"), ["CPIAUCSL", 1],
         "selection.model_v1: expected nonempty text"),
        (("contract", "selection", "model_v1"), ["CPIAUCSL", "CPIAUCSL"],
         "selection.model_v1: duplicate entries"),
        (("contract", "selection", "model_v1"), ["CPIAUCSL", "UNKNOWN"],
         "Selected ID is absent from the registry"),
        (("contract", "selection", "model_v1"), ["CPIAUCSL", "ICSA"],
         "Cadence probes must be separate from model membership"),
        (("contract", "selection", "model_v1"), ["UNRATE"], "Model selection must preserve CPIAUCSL"),
        (("contract", "selection", "cadence_probes"), ["DCOILWTICO", "ICSA"],
         "Cadence probes must include actual selected D/W/Q candidates"),
        (("contract", "availability", "filter_before_aggregation"), 1, "availability: unsupported policy"),
        (("contract", "target_policy", "denominator"), "previous_row",
         "target_policy.denominator: unsupported policy"),
        (("contract", "target_policy", "training_enabled"), 0,
         "target_policy.training_enabled: scientific authorization is absent"),
        (("contract", "target_policy", "outputs"), None, "Three distinct CPI identities are required"),
        (("contract", "target_policy", "outputs"), [], "Three distinct CPI identities are required"),
        (("contract", "target_policy", "outputs", 1, "lag_months"), True, "CPI output: unsupported policy"),
        (("contract", "target_policy", "development_default", "horizon"), True,
         "development_default: unsupported policy"),
        (("contract", "qualification", "status"), "qualified",
         "Metadata checks do not establish acquisition or qualification"),
        (("contract", "qualification", "required_gates"), ["invented"],
         "Missing or unknown qualification gates"),
        (("contract", "qualification", "staleness", "action"), "impute", "staleness: unsupported policy"),
        (("contract", "excluded_inputs"), None, "Missing excluded-input dispositions"),
        (("contract", "excluded_inputs"), [], "Missing excluded-input dispositions"),
        (("contract", "excluded_inputs", 0, "name"), "", "excluded input name: expected nonempty text"),
        (("contract", "excluded_inputs", 0, "reason"), "", "excluded input reason: expected nonempty text"),
    ]
    for sid, tail, value, error in [
        ("UNRATE", ("id",), "unrate", "Invalid series ID"),
        ("UNRATE", ("id",), "A" * 65, "Invalid series ID"),
        ("UNRATE", ("id",), None, "series.id: expected nonempty text"),
        ("UNRATE", ("publisher",), "", "series.publisher: expected nonempty text"),
        ("UNRATE", ("provider",), "FRED", "Only ALFRED declarations belong in this registry"),
        ("UNRATE", ("source_url",), "https://fred.stlouisfed.org/series/UNRATE?api_key=CANARY",
         "source_url must be the exact public metadata page without query credentials"),
        ("UNRATE", ("role",), "corporate", "Invalid macro role"),
        ("UNRATE", ("value_kind",), "percent", "Invalid value_kind"),
        ("UNRATE", ("seasonal_adjustment",), "unknown", "Invalid adjustment"),
        ("UNRATE", ("transformation",), "log", "Source transformation must preserve native units"),
        ("UNRATE", ("provider_frequency",), "Annual", "Unsupported provider frequency"),
        ("ICSA", ("native_cadence",), "M", "Native cadence contradicts provider frequency"),
        ("ICSA", ("period_policy",), "monday_point",
         "Period policy contradicts provider frequency/observation label"),
        ("UNRATE", ("aggregation",), [], "aggregation: expected an object"),
        ("UNRATE", ("aggregation", "mode"), "mean", "Incompatible cadence/aggregation"),
        ("ICSA", ("aggregation", "partial_month_policy"), "partial", "Partial months are unsupported"),
        ("ICSA", ("aggregation", "coverage"), "complete", "Coverage cannot imply calendar completeness"),
        ("DCOILWTICO", ("aggregation", "mode"), "sum", "Only nonannualized period flows can be summed"),
        ("ICSA", ("seasonal_adjustment",), "Seasonally Adjusted Annual Rate",
         "Only nonannualized period flows can be summed"),
        ("UNRATE", ("aggregation", "cross_month_week"), "exclude", "Nonweekly cross-month policy"),
        ("GASREGW", ("aggregation", "cross_month_week"), "end_date",
         "Weekly point samples require point-date assignment"),
        ("ICSA", ("aggregation", "cross_month_week"), "end_date",
         "Cross-month weekly totals must be excluded, never prorated"),
        ("NFCI", ("aggregation", "cross_month_week"), "prorate", "Unsupported cross-month weekly policy"),
        ("UNRATE", ("availability_convention",), "observation_date", "Unsupported availability convention"),
        ("UNRATE", ("staleness_threshold_days",), True, "Staleness threshold must be positive integer days"),
        ("UNRATE", ("staleness_threshold_days",), 0, "Staleness threshold must be positive integer days"),
        ("UNRATE", ("staleness_threshold_days",), 90.0, "Staleness threshold must be positive integer days"),
        ("UNRATE", ("evidence",), None, "Missing research evidence"),
        ("UNRATE", ("evidence",), [], "Missing research evidence"),
        ("UNRATE", ("evidence", 0), {}, "evidence reference: missing or unknown fields"),
        ("UNRATE", ("evidence", 0, "document"), "unknown", "Unknown evidence document"),
        ("UNRATE", ("evidence", 0, "locator"), "NEVER_PRESENT", "Evidence locator does not resolve locally"),
        ("UNRATE", ("metadata", "status"), "qualified", "Unknown or overstated metadata state"),
        ("UNRATE", ("metadata", "verified_fields"), ["invented"], "Unknown verified metadata field"),
        ("UNRATE", ("metadata", "pending_fields"), ["invented"], "Unknown pending metadata gate"),
        ("UNRATE", ("metadata", "pending_fields"), [], "pending_fields: empty list"),
        ("UNRATE", ("metadata", "checked_on"), "2026-02-30", "Invalid metadata check date"),
        ("UNRATE", ("metadata", "checked_on"), "20260908", "Partial metadata needs an ISO date and checked fields"),
        ("UNRATE", ("metadata", "verified_fields"), [], "Partial metadata needs an ISO date and checked fields"),
        ("UNRATE", ("metadata", "status"), "pending", "Pending metadata cannot claim completed checks"),
        ("UNRATE", ("metadata", "verified_fields"), ["id"], "Selected input lacks the required public metadata checks"),
        ("UNRATE", ("qualification_status",), "qualified", "Registry metadata cannot certify source qualification"),
        ("UNRATE", ("qualification_status",), "excluded", "Excluded series cannot be selected"),
        ("UNRATE", ("model_deferral_reason",), "deferred", "Selected model series cannot be marked deferred"),
        ("INDPRO", ("model_deferral_reason",), None,
         "Every nonmodel candidate needs a model deferral reason: expected nonempty text"),
        ("CPIAUCSL", ("seasonal_adjustment",), "Not Seasonally Adjusted",
         "CPI source must preserve its monthly SA index identity"),
    ]:
        cases.append((("registry", "series", rows[sid], *tail), value, error))
    return cases


def edit(registry, contract, path, value):
    pair = copy.deepcopy({"registry": registry, "contract": contract})
    target = pair
    for component in path[:-1]:
        target = target[component]
    target[path[-1]] = copy.deepcopy(value)
    return pair["registry"], pair["contract"]


def v2_contract(contract, *, publication_lags=None, overlap_pairs=None):
    result = copy.deepcopy(contract)
    result["schema"] = "abacus-macro-data-contract-v2"
    result["publication_lags"] = copy.deepcopy(
        publication_lags if publication_lags is not None else {
            "unit": "months",
            "clock_policy": "synthetic monthly release clock",
            "series": {"CPIAUCSL": 0, "UNRATE": 2},
        }
    )
    result["construction_overlap_pairs"] = copy.deepcopy(
        overlap_pairs if overlap_pairs is not None else [["CPIAUCSL", "UNRATE"]]
    )
    return result


def v3_contract(registry, contract):
    registry = copy.deepcopy(registry)
    contract = copy.deepcopy(contract)
    legacy_cpi = next(row for row in registry["series"] if row["id"] == "CPIAUCSL")
    nsa_cpi = copy.deepcopy(legacy_cpi)
    nsa_cpi.update(
        id="CPIAUCNS",
        title="Consumer Price Index for All Urban Consumers: All Items in U.S. City Average",
        seasonal_adjustment="Not Seasonally Adjusted",
        source_url="https://fred.stlouisfed.org/series/CPIAUCNS",
        model_deferral_reason=None,
    )
    legacy_cpi["model_deferral_reason"] = "Legacy SA CPI is retained for the v1 contract only."
    registry["series"].append(nsa_cpi)
    documents = fixture()[2]
    for reference in nsa_cpi["evidence"]:
        documents[reference["document"]] += (
            f"\n{reference['locator']} | CPIAUCNS | exact NSA target evidence"
        )
    contract.update(
        schema="abacus-macro-data-contract-v3",
        selection={
            "model_v1": ["CPIAUCNS", "UNRATE"],
            "cadence_probes": [],
            "purpose": "Native source-level preview; no target labels or model activation.",
        },
        target_policy={
            "schema": "abacus-target-policy-v2",
            "source_series": "CPIAUCNS",
            "role": "target_history",
            "cadence": "M",
            "seasonal_adjustment": "Not Seasonally Adjusted",
            "transformation": "identity",
            "channels": ["level"],
            "target_outputs": [],
            "preview_only": True,
            "final_primary_target_approved": False,
            "final_horizon_approved": False,
            "proposal_1Q_resolved": False,
            "training_enabled": False,
            "inference_enabled": False,
        },
        source_request={
            "purpose": "model_v1",
            "observation_start": "1990-01-01",
            "observation_end": "2025-12-31",
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
        },
    )
    return registry, contract, documents


def v4_contract(registry, contract):
    registry, contract, documents = v3_contract(registry, contract)
    contract.update(
        schema="abacus-macro-data-contract-v4",
        publication_lags={
            "unit": "months",
            "clock_policy": "synthetic monthly release clock",
            "series": {"CPIAUCNS": 0, "UNRATE": 2},
        },
        construction_overlap_pairs=[["CPIAUCNS", "UNRATE"]],
    )
    return registry, contract, documents


class SeriesTests(unittest.TestCase):
    def setUp(self):
        self.registry, self.contract, self.documents = fixture()
        self.rows = {row["id"]: row for row in self.registry["series"]}
        tempfile.gettempdir()  # Resolve the test harness directory before forbidding environment reads.
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for name in ("socket.create_connection", "socket.getaddrinfo", "socket.socket.connect",
                     "http.client.HTTPConnection.connect"):
            self.stack.enter_context(patch(name, side_effect=AssertionError("network forbidden")))
        self.stack.enter_context(patch.object(os._Environ, "__getitem__",
                                             side_effect=AssertionError("environment reads forbidden")))

    def validate(self, registry=None, contract=None, documents=None):
        return validate_series_config(
            self.registry if registry is None else registry,
            self.contract if contract is None else contract,
            evidence_documents=self.documents if documents is None else documents,
        )

    def test_real_declarations_preserve_bytes_digest_candidates_and_selection(self):
        for name, digest in CONFIG_HASHES.items():
            self.assertEqual(hashlib.sha256((LEGACY_ROOT / "config" / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(canonical_config_digest(self.registry, self.contract), DIGEST)
        self.assertIsNone(self.validate())
        self.assertEqual(len(self.registry["series"]), 38)
        self.assertEqual({cadence: sum(r["native_cadence"] == cadence for r in self.registry["series"])
                          for cadence in "MDWQ"}, {"M": 26, "D": 6, "W": 3, "Q": 3})
        self.assertEqual([r["id"] for r in selected_series(self.registry, self.contract)],
                         ["CPIAUCSL", "UNRATE"])
        self.assertEqual([(r["id"], r["native_cadence"], r["aggregation"]["mode"])
                          for r in selected_series(self.registry, self.contract, "cadence_probes")],
                         [("DCOILWTICO", "D", "mean"), ("ICSA", "W", "sum"),
                          ("GDPC1", "Q", "last_released")])

    def test_active_v3_source_preview_is_distinct_and_activation_gates_remain_closed(self):
        active_registry, active_contract = load_series_config(ROOT)
        active_ids = [row["id"] for row in active_registry["series"]]
        self.assertEqual(len(active_ids), 33)
        self.assertEqual(active_ids, active_contract["selection"]["model_v1"])
        self.assertEqual(active_contract["selection"]["cadence_probes"], [])
        self.assertEqual(active_contract["target_policy"]["source_series"], "CPIAUCNS")
        self.assertEqual(active_ids[0], "CPIAUCNS")
        self.assertNotIn("CPIAUCSL", active_ids)

        active_policy = json.loads(
            (ROOT / "config" / "feature_policy.json").read_text(encoding="utf-8")
        )
        self.assertFalse(active_policy["training_approved"])
        self.assertFalse(active_policy["inference_approved"])
        for flag in (
            "final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
            "training_enabled", "inference_enabled",
        ):
            with self.subTest(flag=flag):
                self.assertFalse(active_contract["target_policy"][flag])

        legacy_cpi = self.rows["CPIAUCSL"]
        active_cpi = active_registry["series"][0]
        self.assertNotEqual((legacy_cpi["id"], legacy_cpi["seasonal_adjustment"]),
                            (active_cpi["id"], active_cpi["seasonal_adjustment"]))
        self.assertEqual(legacy_cpi["id"], "CPIAUCSL")
        self.assertEqual(legacy_cpi["seasonal_adjustment"], "Seasonally Adjusted")
        self.assertEqual(active_cpi["id"], "CPIAUCNS")
        self.assertEqual(active_cpi["seasonal_adjustment"], "Not Seasonally Adjusted")
        self.assertNotEqual(canonical_config_digest(active_registry, active_contract), DIGEST)

    def test_exported_series_contract_keeps_legacy_callable_mapping_construction(self):
        contract = SeriesContract(schema="abacus-macro-data-contract-v1")

        self.assertIs(type(contract), dict)
        self.assertEqual(contract, {"schema": "abacus-macro-data-contract-v1"})

    def test_v2_declarations_validate_with_registry_reordering_and_without_mutation(self):
        registry = copy.deepcopy(self.registry)
        registry["series"].reverse()
        contract = v2_contract(self.contract)
        before = copy.deepcopy((registry, contract))

        self.assertIsNone(self.validate(registry, contract))
        self.assertEqual((registry, contract), before)

        pending = v2_contract(
            self.contract,
            publication_lags={
                "unit": "months",
                "clock_policy": "pending policy",
                "series": {},
            },
            overlap_pairs=[],
        )
        self.assertIsNone(self.validate(contract=pending))

    def test_v2_publication_lags_reject_noncanonical_values(self):
        cases = [
            ("unit", "month"),
            ("clock_policy", " "),
            ("series", {"UNKNOWN": 1}),
            ("series", {"CPIAUCSL": True}),
            ("series", {"CPIAUCSL": 0.0}),
            ("series", {"CPIAUCSL": -1}),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                contract = v2_contract(self.contract)
                contract["publication_lags"][field] = value
                with self.assertRaises(SeriesConfigError):
                    self.validate(contract=contract)

    def test_v2_overlap_pairs_reject_malformed_unknown_self_reversed_and_duplicate_pairs(self):
        cases = [
            "not-a-list",
            ["CPIAUCSL"],
            [["CPIAUCSL"]],
            [["CPIAUCSL", "UNRATE", "INDPRO"]],
            [["CPIAUCSL", 1]],
            [["CPIAUCSL", "UNKNOWN"]],
            [["CPIAUCSL", "CPIAUCSL"]],
            [["UNRATE", "CPIAUCSL"]],
            [["CPIAUCSL", "UNRATE"], ["UNRATE", "CPIAUCSL"]],
            [["CPIAUCSL", "UNRATE"], ["CPIAUCSL", "UNRATE"]],
        ]
        for pairs in cases:
            with self.subTest(pairs=pairs):
                contract = v2_contract(self.contract, overlap_pairs=pairs)
                with self.assertRaises(SeriesConfigError):
                    self.validate(contract=contract)

    def test_v4_envelope_joins_the_source_request_to_the_v2_lag_declarations(self):
        registry, contract, documents = v4_contract(self.registry, self.contract)
        before = copy.deepcopy((registry, contract))

        self.assertIsNone(self.validate(registry, contract, documents))
        self.assertEqual((registry, contract), before)

        # Closed in both directions: no predecessor accepts the union, and V4
        # accepts no predecessor's field set.
        for schema in ("abacus-macro-data-contract-v1", "abacus-macro-data-contract-v2",
                       "abacus-macro-data-contract-v3"):
            demoted = copy.deepcopy(contract)
            demoted["schema"] = schema
            with self.assertRaises(SeriesConfigError):
                self.validate(registry, demoted, documents)
        for field in ("publication_lags", "construction_overlap_pairs", "source_request"):
            incomplete = copy.deepcopy(contract)
            del incomplete[field]
            with self.assertRaises(SeriesConfigError):
                self.validate(registry, incomplete, documents)

        # V4 keeps the V3 source-preview allowances, including empty probes, so
        # the lag and overlap validators are reachable rather than dead.
        self.assertEqual(contract["selection"]["cadence_probes"], [])
        unknown = copy.deepcopy(contract)
        unknown["publication_lags"]["series"] = {"NOT_A_SERIES": 0}
        with self.assertRaises(SeriesConfigError):
            self.validate(registry, unknown, documents)
        for pairs in ([["UNRATE", "CPIAUCNS"]], [["CPIAUCNS", "CPIAUCNS"]],
                      [["CPIAUCNS", "UNRATE"], ["CPIAUCNS", "UNRATE"]]):
            disordered = copy.deepcopy(contract)
            disordered["construction_overlap_pairs"] = pairs
            with self.assertRaises(SeriesConfigError):
                self.validate(registry, disordered, documents)

    def test_v2_envelope_is_closed_and_v1_semantics_and_gates_remain_active(self):
        self.assertIsNone(self.validate())

        v1_with_declarations = copy.deepcopy(self.contract)
        v1_with_declarations["publication_lags"] = v2_contract(self.contract)["publication_lags"]
        v1_with_declarations["construction_overlap_pairs"] = []
        with self.assertRaises(SeriesConfigError):
            self.validate(contract=v1_with_declarations)

        v2_without_declarations = copy.deepcopy(self.contract)
        v2_without_declarations["schema"] = "abacus-macro-data-contract-v2"
        with self.assertRaises(SeriesConfigError):
            self.validate(contract=v2_without_declarations)

        for field in (
            "final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
            "training_enabled", "inference_enabled",
        ):
            with self.subTest(field=field):
                contract = v2_contract(self.contract)
                contract["target_policy"][field] = True
                with self.assertRaises(SeriesConfigError):
                    self.validate(contract=contract)

    def test_v2_declarations_change_digest_and_round_trip_through_loader(self):
        contract = v2_contract(self.contract)
        digest = canonical_config_digest(self.registry, contract)
        variants = [
            v2_contract(
                self.contract,
                publication_lags={
                    "unit": "months",
                    "clock_policy": "different synthetic clock",
                    "series": {"CPIAUCSL": 0, "UNRATE": 2},
                },
            ),
            v2_contract(
                self.contract,
                publication_lags={
                    "unit": "months",
                    "clock_policy": "synthetic monthly release clock",
                    "series": {"CPIAUCSL": 1, "UNRATE": 2},
                },
            ),
            v2_contract(self.contract, overlap_pairs=[["CPIAUCSL", "INDPRO"]]),
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertNotEqual(canonical_config_digest(self.registry, variant), digest)

        with tempfile.TemporaryDirectory(prefix="abacus-series-v2-") as directory:
            root = Path(directory)
            write_resources(root, self.registry, contract)
            self.assertEqual(
                load_series_config(root, evidence_documents=self.documents),
                (self.registry, contract),
            )

    def test_v3_source_preview_contract_is_closed_and_preserves_exact_nsa_target(self):
        registry, contract, documents = v3_contract(self.registry, self.contract)
        before = copy.deepcopy((registry, contract, documents))
        self.assertIsNone(validate_series_config(registry, contract, evidence_documents=documents))
        self.assertEqual([row["id"] for row in selected_series(registry, contract)], ["CPIAUCNS", "UNRATE"])
        self.assertEqual((registry, contract, documents), before)
        changed = copy.deepcopy(contract)
        changed["source_request"]["observation_end"] = "2025-12-30"
        self.assertNotEqual(canonical_config_digest(registry, contract),
                            canonical_config_digest(registry, changed))
        no_probes = copy.deepcopy(contract)
        no_probes["selection"]["cadence_probes"] = []
        self.assertIsNone(validate_series_config(registry, no_probes, evidence_documents=documents))

    def test_v3_rejects_legacy_target_fields_and_unapproved_request_or_identity_changes(self):
        registry, contract, documents = v3_contract(self.registry, self.contract)
        cases = [
            (("source_request", "observation_end"), "2024-12-31"),
            (("target_policy", "source_series"), "CPIAUCSL"),
            (("target_policy", "seasonal_adjustment"), "Seasonally Adjusted"),
            (("target_policy", "target_outputs"), [{"id": "CPIAUCNS_yoy_fraction"}]),
            (("target_policy", "training_enabled"), True),
            (("target_policy", "inference_enabled"), True),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                edited = copy.deepcopy(contract)
                target = edited
                for component in path[:-1]:
                    target = target[component]
                target[path[-1]] = value
                with self.assertRaises(SeriesConfigError):
                    validate_series_config(registry, edited, evidence_documents=documents)
        extra = copy.deepcopy(contract)
        extra["source_request"]["approved_range"] = True
        with self.assertRaises(SeriesConfigError):
            validate_series_config(registry, extra, evidence_documents=documents)

    def test_v1_and_v2_do_not_accept_v3_source_request_fields(self):
        with self.assertRaises(SeriesConfigError):
            validate_series_config(
                self.registry,
                {**copy.deepcopy(self.contract), "source_request": {}},
                evidence_documents=self.documents,
            )
        v2 = v2_contract(self.contract)
        v2["source_request"] = {}
        with self.assertRaises(SeriesConfigError):
            validate_series_config(self.registry, v2, evidence_documents=self.documents)

    def test_validation_digest_and_selection_preserve_values_types_and_aliases(self):
        before = copy.deepcopy((self.registry, self.contract, self.documents))
        self.validate()
        canonical_config_digest(self.registry, self.contract)
        result = selected_series(self.registry, self.contract)
        self.assertEqual((self.registry, self.contract, self.documents), before)
        self.assertIs(result[0], self.rows["CPIAUCSL"])
        self.assertIs(result[1]["metadata"], self.rows["UNRATE"]["metadata"])
        self.assertIs(type(result[0]["staleness_threshold_days"]), int)
        self.assertIs(type(result[0]["metadata"]["checked_on"]), str)
        self.assertIs(self.contract["target_policy"]["training_enabled"], False)
        result.reverse()
        self.assertEqual(self.contract["selection"]["model_v1"], ["CPIAUCSL", "UNRATE"])
        result[0]["notes"] = "caller-owned original declaration"
        self.assertEqual(self.rows["UNRATE"]["notes"], "caller-owned original declaration")

    def test_declaration_negatives_have_exact_errors_without_mutation(self):
        for path, value, expected in invalid_edits(self.registry):
            with self.subTest(path=path, value=value):
                registry, contract = edit(self.registry, self.contract, path, value)
                before = copy.deepcopy((registry, contract, self.documents))
                with self.assertRaises(SeriesConfigError) as caught:
                    self.validate(registry, contract)
                self.assertEqual(str(caught.exception), expected)
                self.assertNotIn("CANARY", str(caught.exception))
                self.assertEqual((registry, contract, self.documents), before)

    def test_missing_and_unknown_fields_and_top_level_shapes(self):
        for obj, where in ((self.registry, "registry"), (self.contract, "contract"),
                           (self.rows["UNRATE"], "series")):
            key = next(iter(obj))
            saved = obj.pop(key)
            with self.assertRaisesRegex(SeriesConfigError, f"{where}: missing or unknown fields"):
                self.validate()
            obj[key] = saved
            obj["unknown"] = True
            with self.assertRaisesRegex(SeriesConfigError, f"{where}: missing or unknown fields"):
                self.validate()
            del obj["unknown"]
        for invalid in (None, [], "", 1, {1: "nonstring key"}):
            with self.subTest(invalid=invalid), self.assertRaises(SeriesConfigError):
                validate_series_config(invalid, self.contract, evidence_documents=self.documents)
        with self.assertRaisesRegex(SeriesConfigError, "contract: expected an object"):
            validate_series_config(self.registry, [], evidence_documents=self.documents)

    def test_duplicate_series_and_exclusions_are_rejected(self):
        self.registry["series"].append(copy.deepcopy(self.registry["series"][0]))
        with self.assertRaisesRegex(SeriesConfigError, "Duplicate series ID"):
            self.validate()
        self.registry["series"].pop()
        self.contract["excluded_inputs"].append(copy.deepcopy(self.contract["excluded_inputs"][0]))
        with self.assertRaisesRegex(SeriesConfigError, "Duplicate excluded-input disposition"):
            self.validate()

    def test_pending_nonmodel_metadata_and_native_modes_are_preserved(self):
        self.rows["INDPRO"]["metadata"].update(status="pending", checked_on=None, verified_fields=[])
        self.rows["INDPRO"]["qualification_status"] = "excluded"
        self.rows["DCOILWTICO"]["aggregation"]["mode"] = "last"
        self.rows["ICSA"]["aggregation"].update(mode="mean", cross_month_week="end_date")
        self.validate()
        self.assertEqual([r["id"] for r in selected_series(self.registry, self.contract)],
                         ["CPIAUCSL", "UNRATE"])
        self.rows["INDPRO"]["metadata"]["checked_on"] = "2026-09-08"
        with self.assertRaisesRegex(SeriesConfigError, "Pending metadata cannot claim completed checks"):
            self.validate()

    def test_daily_period_flow_sums_are_valid_but_weekly_point_sums_are_not(self):
        self.rows["DCOILWTICO"].update(value_kind="period_flow")
        self.rows["DCOILWTICO"]["aggregation"]["mode"] = "sum"
        self.validate()
        self.rows["GASREGW"].update(value_kind="period_flow")
        self.rows["GASREGW"]["aggregation"].update(mode="sum", cross_month_week="exclude")
        with self.assertRaisesRegex(SeriesConfigError, "Point samples cannot be summed"):
            self.validate()

    def test_selected_series_order_unknown_purpose_and_absent_id(self):
        self.contract["selection"]["model_v1"].reverse()
        self.assertEqual([r["id"] for r in selected_series(self.registry, self.contract)],
                         ["UNRATE", "CPIAUCSL"])
        with self.assertRaisesRegex(SeriesConfigError, "Unknown selection purpose"):
            selected_series(self.registry, self.contract, "all")
        self.contract["selection"]["model_v1"].append("MISSING")
        with self.assertRaisesRegex(SeriesConfigError, "Selected ID is absent from the registry"):
            selected_series(self.registry, self.contract)

    def test_companion_selection_is_explicit_and_preserves_the_legacy_scope(self):
        before = copy.deepcopy((self.registry, self.contract))
        selection: CompanionSelectionPolicy = {
            "purpose": "qualification_companions",
            "series_ids": ["INDPRO"],
        }
        result = selected_companion_series(self.registry, self.contract, selection)
        self.assertEqual([row["id"] for row in result], ["INDPRO"])
        self.assertIs(result[0], self.rows["INDPRO"])
        self.assertEqual((self.registry, self.contract), before)
        self.assertEqual(canonical_config_digest(self.registry, self.contract), DIGEST)
        self.assertEqual([row["id"] for row in selected_series(self.registry, self.contract)],
                         ["CPIAUCSL", "UNRATE"])
        self.assertEqual([
            row["id"] for row in selected_series(self.registry, self.contract, "cadence_probes")
        ], ["DCOILWTICO", "ICSA", "GDPC1"])

    def test_companion_purpose_cannot_enter_the_v1_selector(self):
        with self.assertRaisesRegex(SeriesConfigError, "Unknown selection purpose"):
            selected_series(self.registry, self.contract, "qualification_companions")
        with self.assertRaisesRegex(SeriesConfigError, "Companion selection requires"):
            selected_companion_series(
                self.registry, self.contract,
                {"purpose": "model_v1", "series_ids": ["INDPRO"]},
            )
        with self.assertRaisesRegex(SeriesConfigError, "Companion selection requires"):
            selected_companion_series(
                self.registry, self.contract,
                {"purpose": "cadence_probes", "series_ids": ["INDPRO"]},
            )
        with self.assertRaisesRegex(SeriesConfigError, "missing or unknown fields"):
            selected_companion_series(
                self.registry, self.contract,
                {"purpose": "qualification_companions", "model_v1": ["INDPRO"]},
            )

    def test_companion_selection_rejects_overlap_duplicates_and_unavailable_ids(self):
        for series_ids, expected in (
            (["CPIAUCSL"], "separate from model_v1 and cadence_probes"),
            (["DCOILWTICO"], "separate from model_v1 and cadence_probes"),
            (["INDPRO", "INDPRO"], "duplicate entries"),
            (["UNKNOWN"], "Companion ID is absent from the registry"),
            (["CPIAUCNS"], "Companion ID is absent from the registry"),
            ([], "companion selection.series_ids: empty list"),
            (["INDPRO", 1], "companion selection.series_ids: expected nonempty text"),
        ):
            with self.subTest(series_ids=series_ids), self.assertRaisesRegex(SeriesConfigError, expected):
                selected_companion_series(
                    self.registry, self.contract,
                    {"purpose": "qualification_companions", "series_ids": series_ids},
                )
        self.assertNotIn("CPIAUCNS", self.rows)

    def test_digest_retains_legacy_tuple_integer_key_and_unicode_representations(self):
        self.assertEqual(canonical_config_digest({"x": (1, "π", None)}, {}),
                         canonical_config_digest({"x": [1, "π", None]}, {}))
        self.assertEqual(canonical_config_digest({1: "value"}, {}),
                         canonical_config_digest({"1": "value"}, {}))
        self.assertNotEqual(canonical_config_digest({"x": True}, {}),
                            canonical_config_digest({"x": 1}, {}))
        self.assertNotEqual(canonical_config_digest({"x": 1.0}, {}),
                            canonical_config_digest({"x": 1}, {}))
        self.contract["workflow"]["corporate_targets"] = ()
        for name in ("preserve_raw_fields", "separate_clocks", "source_urls"):
            self.contract["availability"][name] = tuple(self.contract["availability"][name])
        self.contract["qualification"]["staleness"]["report_separately"] = tuple(
            self.contract["qualification"]["staleness"]["report_separately"]
        )
        self.validate()
        self.assertEqual(canonical_config_digest(self.registry, self.contract), DIGEST)

    def test_digest_order_and_finite_json_errors(self):
        reordered = dict(reversed(list(self.registry.items())))
        self.assertEqual(canonical_config_digest(reordered, self.contract), DIGEST)
        reversed_rows = copy.deepcopy(self.registry)
        reversed_rows["series"].reverse()
        self.assertNotEqual(canonical_config_digest(reversed_rows, self.contract), DIGEST)
        cycle = []
        cycle.append(cycle)
        for value in (float("nan"), float("inf"), -float("inf"), object(), {1, 2}, cycle):
            with self.subTest(kind=type(value).__name__), self.assertRaisesRegex(
                SeriesConfigError, "Configuration must be finite JSON data"
            ):
                canonical_config_digest({"value": value}, {})

    def test_exact_id_evidence_tokens_reject_prefix_suffix_and_identifier_neighbors(self):
        row = self.rows["UNRATE"]
        row["evidence"] = [{"document": "combined", "locator": "TOKEN_FIXTURE"}]
        for token in ("UNRATE", "(UNRATE)", "series:UNRATE.", " UNRATE ", "UNRATE/"):
            with self.subTest(token=token):
                docs = dict(self.documents, combined=self.documents["combined"] + "\nTOKEN_FIXTURE " + token)
                self.validate(documents=docs)
        for token in ("UNRAT", "UNRATES", "XUNRATE", "_UNRATE", "UNRATE_", "1UNRATE", "UNRATE2"):
            with self.subTest(token=token), self.assertRaisesRegex(
                SeriesConfigError, "Evidence does not name the exact series"
            ):
                docs = dict(self.documents, combined=self.documents["combined"] + "\nTOKEN_FIXTURE " + token)
                self.validate(documents=docs)

    def test_truncated_selected_id_cannot_reuse_full_id_evidence(self):
        row = self.rows["UNRATE"]
        row.update(id="UNRAT", source_url="https://fred.stlouisfed.org/series/UNRAT")
        self.contract["selection"]["model_v1"] = ["CPIAUCSL", "UNRAT"]
        with self.assertRaisesRegex(SeriesConfigError, "Evidence does not name the exact series"):
            self.validate()

    def test_supplied_evidence_is_authoritative_and_uses_no_filesystem(self):
        with patch.object(Path, "resolve", side_effect=AssertionError("root discovery")), \
             patch.object(Path, "read_text", side_effect=AssertionError("filesystem read")), \
             patch.object(Path, "open", side_effect=AssertionError("filesystem open")):
            self.validate()
            validate_series_config(self.registry, self.contract, project_root="/unavailable",
                                   evidence_documents=self.documents)
            with self.assertRaisesRegex(SeriesConfigError, "explicit project_root or evidence_documents"):
                validate_series_config(self.registry, self.contract)
            with self.assertRaisesRegex(SeriesConfigError, "explicit project_root is required"):
                load_series_config()
            with self.assertRaisesRegex(SeriesConfigError, "Evidence locator does not resolve locally"):
                validate_series_config(self.registry, self.contract, project_root=ROOT,
                                       evidence_documents={"combined": "", "companion": ""})

    def test_supplied_evidence_requires_exact_names_and_text(self):
        for documents in ({}, {"combined": "text"}, dict(self.documents, extra="text"), [],
                          dict(self.documents, combined=b"bytes"), dict(self.documents, combined=1)):
            with self.subTest(documents=documents), self.assertRaisesRegex(SeriesConfigError, "Supplied evidence"):
                validate_series_config(self.registry, self.contract, evidence_documents=documents)

    def test_supplied_evidence_checks_paths_without_resolving_local_symlinks(self):
        original = self.registry["evidence_documents"]["combined"]
        for path in ("/tmp/evidence.md", "../research/evidence.md", "research/../../outside.md",
                     "research", "research/..", "elsewhere/evidence.md"):
            self.registry["evidence_documents"]["combined"] = path
            with self.subTest(path=path), self.assertRaisesRegex(
                SeriesConfigError, "Evidence must resolve inside project research/"
            ):
                self.validate()
        for path in ("./research/file.md", "config/../research/file.md", "research/../research/file.md"):
            self.registry["evidence_documents"]["combined"] = path
            self.validate()
        self.registry["evidence_documents"]["combined"] = original

    def test_explicit_root_load_and_supplied_documents_without_local_research(self):
        with tempfile.TemporaryDirectory(prefix="abacus-series-resources-") as directory:
            root = Path(directory)
            write_resources(root, self.registry, self.contract)
            loaded = load_series_config(root, evidence_documents=self.documents)
            self.assertEqual(loaded, (self.registry, self.contract))
            self.assertIsNot(loaded[0]["series"][0], self.registry["series"][0])
            with self.assertRaisesRegex(SeriesConfigError, "Missing local evidence document: combined"):
                load_series_config(root)
            write_resources(root, self.registry, self.contract, self.documents)
            self.assertEqual(load_series_config(str(root)), loaded)
            validate_series_config(*loaded, project_root=root)

    def test_root_cannot_fall_back_to_local_checkout_evidence(self):
        with tempfile.TemporaryDirectory(prefix="abacus-series-empty-") as directory:
            with self.assertRaisesRegex(SeriesConfigError, "Cannot read configuration file alfred_series.json"):
                load_series_config(directory)
            with self.assertRaisesRegex(SeriesConfigError, "Missing local evidence document"):
                validate_series_config(self.registry, self.contract, project_root=directory)

    def test_local_evidence_path_traversal_symlink_missing_and_invalid_utf8(self):
        with tempfile.TemporaryDirectory(prefix="abacus-series-paths-") as directory:
            base = Path(directory)
            root = base / "resources"
            write_resources(root, self.registry, self.contract, self.documents)
            outside = base / "outside.md"
            outside.write_text(self.documents["combined"], encoding="utf-8")
            link = root / "research/link.md"
            link.symlink_to(outside)
            original = self.registry["evidence_documents"]["combined"]
            for path in ("../outside.md", str(outside), "research/link.md"):
                self.registry["evidence_documents"]["combined"] = path
                with self.subTest(path=path), self.assertRaisesRegex(SeriesConfigError, "Evidence must resolve"):
                    validate_series_config(self.registry, self.contract, project_root=root)
            self.registry["evidence_documents"]["combined"] = original
            evidence = root / original
            evidence.write_bytes(b"\xff")
            with self.assertRaisesRegex(SeriesConfigError, "Missing local evidence document: combined"):
                validate_series_config(self.registry, self.contract, project_root=root)
            evidence.unlink()
            with self.assertRaisesRegex(SeriesConfigError, "Missing local evidence document: combined"):
                validate_series_config(self.registry, self.contract, project_root=root)

    def test_loader_json_duplicate_constants_overflow_syntax_encoding_and_shapes(self):
        with tempfile.TemporaryDirectory(prefix="abacus-series-json-") as directory:
            root = Path(directory)
            write_resources(root, self.registry, self.contract)
            path = root / "config/alfred_series.json"
            cases = [
                (b'{"schema": 1, "schema": 2}', "JSON: duplicate object key"),
                (b'{"x": NaN}', "JSON: nonfinite numeric constant"),
                (b'{"x": Infinity}', "JSON: nonfinite numeric constant"),
                (b'{"x": -Infinity}', "JSON: nonfinite numeric constant"),
                (b'{"x": 1e999}', "Configuration must be finite JSON data"),
                (b'{"CANARY": broken}', "Cannot read configuration file alfred_series.json"),
                (b"\xff", "Cannot read configuration file alfred_series.json"),
                (b"[]", "registry: expected an object"),
            ]
            for content, expected in cases:
                path.write_bytes(content)
                with self.subTest(content=content), self.assertRaises(SeriesConfigError) as caught:
                    load_series_config(root, evidence_documents=self.documents)
                self.assertEqual(str(caught.exception), expected)
            path.unlink()
            with self.assertRaisesRegex(SeriesConfigError, "Cannot read configuration file alfred_series.json"):
                load_series_config(root, evidence_documents=self.documents)

    def test_legacy_wrapper_uses_canonical_functions_error_class_and_default_root(self):
        spec = importlib.util.spec_from_file_location("series_compat_fixture", ROOT / "notebook/abacus_series.py")
        self.assertIsNotNone(spec)
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        self.assertIs(wrapper.SeriesConfigError, SeriesConfigError)
        self.assertIs(wrapper.canonical_config_digest, canonical_config_digest)
        self.assertIs(wrapper.selected_series, selected_series)
        active = load_series_config(ROOT)
        self.assertEqual(wrapper.load_series_config(), active)
        self.assertIsNone(wrapper.validate_series_config(*active, project_root=ROOT))
        with patch.object(Path, "resolve", side_effect=AssertionError("discovery")):
            wrapper.validate_series_config(self.registry, self.contract, evidence_documents=self.documents)


class InstalledSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Build only this seam and its stable dependencies while other seam
        # workers may be editing the rest of the package.
        cls.temporary = tempfile.TemporaryDirectory(prefix="abacus-series-wheel-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        staging = cls.root / "staging"
        package = staging / "src/abacus_core"
        package.mkdir(parents=True)
        for name in ("__init__.py", "types.py", "series.py", "py.typed"):
            shutil.copyfile(ROOT / "src/abacus_core" / name, package / name)
        shutil.copyfile(ROOT / "pyproject.toml", staging / "pyproject.toml")
        env = {"PYTHONDONTWRITEBYTECODE": "1", "PIP_CONFIG_FILE": os.devnull}
        built = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "build", "--wheel", "--no-isolation",
             "--outdir", str(cls.root / "wheels"), str(staging)],
            cwd=cls.root, env=env, capture_output=True, text=True, timeout=60,
        )
        if built.returncode:
            raise AssertionError(built.stdout + built.stderr)
        wheel, = (cls.root / "wheels").glob("*.whl")
        cls.site = cls.root / "site"
        installed = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "pip", "install", "--no-deps", "--no-index",
             "--no-compile", "--disable-pip-version-check", "--target", str(cls.site), str(wheel)],
            cwd=cls.root, env=env, capture_output=True, text=True, timeout=60,
        )
        if installed.returncode:
            raise AssertionError(installed.stdout + installed.stderr)
        registry, contract, documents = fixture()
        cls.resources = cls.root / "resources"
        write_resources(cls.resources, registry, contract, documents)
        cls.payload = cls.root / "payload.json"
        cls.payload.write_text(json.dumps([registry, contract, documents]), encoding="utf-8")
        cls.cwd = cls.root / "unrelated"
        cls.cwd.mkdir()

    def run_python(self, body, *, optimized=False):
        prelude = f"import sys\nsys.path.insert(0, {str(self.site)!r})\n"
        flags = ["-I", "-S", "-B"] + (["-O"] if optimized else [])
        result = subprocess.run(
            [sys.executable, *flags, "-c", prelude + body], cwd=self.cwd, env={},
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_installed_import_is_inert_and_has_no_repository_or_optional_dependencies(self):
        self.run_python(f"""
import builtins, importlib.abc, io, os, pathlib, socket
from unittest.mock import patch
from contextlib import ExitStack
attempts = []
blocked = {{"numpy", "pandas", "pydantic", "streamlit", "plotly", "torch", "torch_geometric",
           "xgboost", "sklearn", "statsmodels", "requests", "notebook", "abacus_series"}}
class BlockedImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempts.append(fullname)
            raise AssertionError("optional/legacy import: " + fullname)
sys.meta_path.insert(0, BlockedImports())
def denied(*args, **kwargs):
    attempts.append("resource/environment/network")
    raise AssertionError("import side effect")
with ExitStack() as stack:
    for owner, name in ((builtins, "open"), (io, "open"), (os._Environ, "__getitem__"),
                        (pathlib.Path, "resolve"), (pathlib.Path, "read_text"),
                        (pathlib.Path, "read_bytes"), (socket, "socket"),
                        (socket, "getaddrinfo")):
        stack.enter_context(patch.object(owner, name, side_effect=denied))
    import abacus_core.series as series
    assert series.canonical_config_digest({{"x": (1, 2)}}, {{}})
assert not attempts, attempts
assert not (blocked & set(sys.modules)), blocked & set(sys.modules)
assert str(series.__file__).startswith({str(self.site)!r})
assert not any(path.startswith({str(ROOT)!r}) for path in sys.path)
""")

    def test_installed_arbitrary_cwd_explicit_resources_and_supplied_evidence(self):
        self.run_python(f"""
import json
from pathlib import Path
from unittest.mock import patch
from abacus_core.series import *
r, c, evidence = json.loads(Path({str(self.payload)!r}).read_text())
assert load_series_config({str(self.resources)!r}) == (r, c)
assert canonical_config_digest(r, c) == {DIGEST!r}
assert len(r["series"]) == 38
assert [row["id"] for row in selected_series(r, c)] == ["CPIAUCSL", "UNRATE"]
with patch.object(Path, "read_text", side_effect=AssertionError("resource fallback")), \
     patch.object(Path, "resolve", side_effect=AssertionError("root discovery")):
    validate_series_config(r, c, evidence_documents=evidence)
    try:
        validate_series_config(r, c)
    except SeriesConfigError as exc:
        assert str(exc) == "An explicit project_root or evidence_documents is required"
    else:
        raise AssertionError("implicit resources accepted")
    try:
        load_series_config()
    except SeriesConfigError as exc:
        assert "explicit project_root" in str(exc)
    else:
        raise AssertionError("implicit root accepted")
""")

    def test_optimized_python_keeps_all_validation_active(self):
        self.run_python(f"""
import json
from pathlib import Path
from abacus_core.series import SeriesConfigError, validate_series_config, load_series_config
r, c, evidence = json.loads(Path({str(self.payload)!r}).read_text())
load_series_config({str(self.resources)!r})
del r["series"][0]["id"]
try:
    validate_series_config(r, c, evidence_documents=evidence)
except SeriesConfigError as exc:
    if str(exc) != "series: missing or unknown fields":
        raise AssertionError(str(exc))
else:
    raise AssertionError("optimized interpreter bypassed validation")
""", optimized=True)


if __name__ == "__main__":
    unittest.main()
