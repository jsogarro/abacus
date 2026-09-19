"""Exercise the real, credential-free source-config loader and runtime validator."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = ROOT / "resources/history/dm1-v1"
sys.path.insert(0, str(ROOT / "notebook"))
from abacus_series import (SeriesConfigError, canonical_config_digest, load_series_config as _load_series_config,
                           selected_series, validate_series_config)


def load_series_config(project_root=LEGACY_ROOT):
    # These authoring-resource tests use the complete local research explicitly;
    # a recovered adapter's parent contains only the delivered excerpt resources.
    return _load_series_config(project_root)


class SeriesConfigTests(unittest.TestCase):
    def setUp(self):
        self.registry, self.contract = load_series_config(LEGACY_ROOT)
        self.rows = {row["id"]: row for row in self.registry["series"]}

    def validate(self):
        return validate_series_config(self.registry, self.contract, project_root=LEGACY_ROOT)

    def assert_invalid(self, message):
        with self.assertRaisesRegex(SeriesConfigError, message):
            self.validate()

    def load_with_registry_text(self, content):
        read_text = Path.read_text

        def supplied_text(path, *args, **kwargs):
            if path == LEGACY_ROOT / "config" / "alfred_series.json":
                return content
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", supplied_text):
            return load_series_config(LEGACY_ROOT)

    def test_real_files_load_without_credentials_network_or_mutation(self):
        before = copy.deepcopy((self.registry, self.contract))
        with patch.dict(os.environ, {}, clear=True), patch("socket.socket", side_effect=AssertionError("network")):
            registry, contract = load_series_config()
            self.validate()
        self.assertEqual((registry, contract), before)
        self.assertEqual((self.registry, self.contract), before)
        self.assertEqual(len(registry["series"]), 38)
        self.assertEqual({c: sum(r["native_cadence"] == c for r in registry["series"])
                          for c in "MDWQ"}, {"M": 26, "D": 6, "W": 3, "Q": 3})

    def test_model_selection_and_actual_cadence_probes_are_separate(self):
        model = selected_series(self.registry, self.contract)
        probes = selected_series(self.registry, self.contract, "cadence_probes")
        self.assertEqual([r["id"] for r in model], ["CPIAUCSL", "UNRATE"])
        self.assertEqual([(r["id"], r["native_cadence"], r["aggregation"]["mode"]) for r in probes],
                         [("DCOILWTICO", "D", "mean"), ("ICSA", "W", "sum"), ("GDPC1", "Q", "last_released")])
        self.assertTrue(all(r["model_deferral_reason"] for r in probes))
        self.assertTrue(all(r["qualification_status"] == "not_acquired" for r in model + probes))
        with self.assertRaisesRegex(SeriesConfigError, "Unknown selection purpose"):
            selected_series(self.registry, self.contract, "all")

    def test_duplicate_invalid_and_unknown_selected_ids_fail(self):
        original = copy.deepcopy(self.registry)
        self.registry["series"].append(copy.deepcopy(self.rows["CPIAUCSL"]))
        self.assert_invalid("Duplicate series ID")
        for sid in ("bad id", "../CPIAUCSL", "cpi/series", "", None, [], "A" * 65):
            with self.subTest(id=sid):
                self.registry = copy.deepcopy(original)
                self.registry["series"][0]["id"] = sid
                self.assert_invalid("ID|nonempty text")
        self.registry = original
        self.contract["selection"]["model_v1"].append("UNKNOWN")
        self.assert_invalid("absent from the registry")

    def test_selection_duplicates_overlap_and_missing_cadence_fail(self):
        original = copy.deepcopy(self.contract)
        for group, ids, error in (
            ("model_v1", ["CPIAUCSL", "CPIAUCSL"], "duplicate entries"),
            ("model_v1", ["CPIAUCSL", "DCOILWTICO"], "separate from model"),
            ("cadence_probes", ["DCOILWTICO", "ICSA"], "D/W/Q"),
            ("model_v1", ["UNRATE"], "preserve CPIAUCSL"),
        ):
            with self.subTest(group=group, ids=ids):
                self.contract = copy.deepcopy(original)
                self.contract["selection"][group] = ids
                self.assert_invalid(error)

    def test_missing_fields_unknown_schemas_and_wrong_shapes_fail(self):
        for key in ("units", "publisher", "role", "period_policy", "availability_convention", "metadata"):
            with self.subTest(field=key):
                value = self.rows["UNRATE"].pop(key)
                self.assert_invalid("missing or unknown fields")
                self.rows["UNRATE"][key] = value
        self.registry["schema"] = "future-schema"
        self.assert_invalid("registry schema")
        self.registry["schema"] = "abacus-alfred-series-v1"
        self.contract["schema"] = "future-schema"
        self.assert_invalid("contract schema")
        self.contract["schema"] = "abacus-macro-data-contract-v1"
        for value in (None, [], "wrong"):
            with self.subTest(shape=value):
                self.rows["UNRATE"]["aggregation"] = value
                self.assert_invalid("expected an object")

    def test_catalog_size_and_unknown_fields_fail(self):
        original = self.registry["series"]
        for rows in (original[:29], original * 2):
            self.registry["series"] = rows
            self.assert_invalid("30–50")
        self.registry["series"] = original
        self.rows["UNRATE"]["automatic_model_inclusion"] = True
        self.assert_invalid("unknown fields")

    def test_native_cadence_and_observation_labels_are_checked(self):
        for field, value in (("native_cadence", "M"), ("provider_frequency", "Annual"),
                             ("period_policy", "week_ending_friday")):
            with self.subTest(field=field):
                old = self.rows["ICSA"][field]
                self.rows["ICSA"][field] = value
                self.assert_invalid("cadence|frequency|Period policy")
                self.rows["ICSA"][field] = old
        self.registry["period_policies"]["week_ending_saturday"]["start"] = "observation_date"
        self.assert_invalid("period_policies")

    def test_cadence_and_aggregation_compatibility(self):
        for sid, modes in (("CPIAUCSL", ("sum", "mean", "last_released")),
                           ("GDPC1", ("sum", "mean", "passthrough")),
                           ("DCOILWTICO", ("passthrough", "last_released", "median")),
                           ("ICSA", ("passthrough", "last_released"))):
            for mode in modes:
                with self.subTest(sid=sid, mode=mode):
                    old = self.rows[sid]["aggregation"]["mode"]
                    self.rows[sid]["aggregation"]["mode"] = mode
                    self.assert_invalid("Incompatible cadence/aggregation")
                    self.rows[sid]["aggregation"]["mode"] = old

    def test_rates_prices_indexes_and_annualized_flows_cannot_be_summed(self):
        for sid in ("DFF", "DCOILWTICO", "DTWEXBGS", "NFCI", "GASREGW"):
            with self.subTest(sid=sid):
                old = self.rows[sid]["aggregation"]["mode"]
                self.rows[sid]["aggregation"]["mode"] = "sum"
                self.assert_invalid("Only nonannualized period flows")
                self.rows[sid]["aggregation"]["mode"] = old
        self.rows["ICSA"]["seasonal_adjustment"] = "Seasonally Adjusted Annual Rate"
        self.assert_invalid("Only nonannualized period flows")

    def test_valid_higher_frequency_modes_do_not_include_probes_in_model(self):
        self.rows["DCOILWTICO"]["aggregation"]["mode"] = "last"
        self.rows["ICSA"]["aggregation"]["mode"] = "mean"
        self.validate()
        self.assertEqual([r["id"] for r in selected_series(self.registry, self.contract)],
                         ["CPIAUCSL", "UNRATE"])

    def test_cross_month_weeks_and_point_samples_fail_closed(self):
        for policy in ("prorate", "end_date", "point_date"):
            with self.subTest(policy=policy):
                self.rows["ICSA"]["aggregation"]["cross_month_week"] = policy
                self.assert_invalid("weekly totals must be excluded")
        self.rows["ICSA"]["aggregation"]["cross_month_week"] = "exclude"
        self.rows["GASREGW"]["aggregation"]["cross_month_week"] = "end_date"
        self.assert_invalid("point-date")
        self.rows["GASREGW"]["aggregation"].update(mode="sum", cross_month_week="exclude")
        self.rows["GASREGW"]["value_kind"] = "period_flow"
        self.assert_invalid("Point samples cannot be summed")

    def test_partial_months_and_invented_completeness_are_rejected(self):
        for field, value, error in (("partial_month_policy", "include_current", "Partial months"),
                                    ("coverage", "all_business_days_observed", "Coverage")):
            old = self.rows["DCOILWTICO"]["aggregation"][field]
            self.rows["DCOILWTICO"]["aggregation"][field] = value
            self.assert_invalid(error)
            self.rows["DCOILWTICO"]["aggregation"][field] = old

    def test_staleness_threshold_requires_integer_calendar_days(self):
        for invalid in (0, -1, True, 1.5, "45", None):
            with self.subTest(threshold=invalid):
                self.rows["UNRATE"]["staleness_threshold_days"] = invalid
                self.assert_invalid("Staleness threshold")

    def test_pending_metadata_is_allowed_only_outside_selection(self):
        pending = dict(status="pending", checked_on=None, verified_fields=[],
                       pending_fields=self.rows["INDPRO"]["metadata"]["pending_fields"])
        self.rows["INDPRO"]["metadata"] = copy.deepcopy(pending)
        self.validate()
        self.rows["UNRATE"]["metadata"] = pending
        self.assert_invalid("Selected input lacks")

    def test_selected_metadata_missing_checks_unknown_states_and_false_qualification_fail(self):
        metadata = copy.deepcopy(self.rows["UNRATE"]["metadata"])
        for field, value in (("status", "verified"), ("checked_on", "2026-02-30"),
                             ("verified_fields", ["id"]), ("pending_fields", [])):
            with self.subTest(field=field):
                self.rows["UNRATE"]["metadata"] = copy.deepcopy(metadata)
                self.rows["UNRATE"]["metadata"][field] = value
                self.assert_invalid("metadata|Selected input|empty list")
        self.rows["UNRATE"]["metadata"] = metadata
        for status in ("qualified", "acquired", "unknown", "excluded"):
            self.rows["UNRATE"]["qualification_status"] = status
            self.assert_invalid("qualification|Excluded series")

    def test_local_evidence_must_resolve_and_name_the_exact_id(self):
        original = copy.deepcopy(self.rows["UNRATE"]["evidence"])
        for refs in ([], [{"document": "missing", "locator": "anything"}],
                     [{"document": "combined", "locator": "not a real locator"}],
                     [{"document": "combined", "locator": "| CF4 "}]):
            with self.subTest(refs=refs):
                self.rows["UNRATE"]["evidence"] = refs
                self.assert_invalid("evidence|Evidence")
        self.rows["UNRATE"]["evidence"] = original
        for path in ("../outside.md", str(LEGACY_ROOT / "README.md"), "research/missing-source.md"):
            self.registry["evidence_documents"]["combined"] = path
            self.assert_invalid("Evidence must resolve|Missing local evidence")

    def test_local_evidence_rejects_truncated_selected_id(self):
        row = self.rows["UNRATE"]
        row["id"] = "UNRAT"
        row["source_url"] = "https://fred.stlouisfed.org/series/UNRAT"
        self.contract["selection"]["model_v1"] = [
            "UNRAT" if sid == "UNRATE" else sid
            for sid in self.contract["selection"]["model_v1"]
        ]
        self.assert_invalid("Evidence does not name the exact series")

    def test_public_source_urls_must_match_and_do_not_leak_rejected_values(self):
        self.rows["UNRATE"]["source_url"] += "?api_key=secret-canary"
        with self.assertRaises(SeriesConfigError) as caught:
            self.validate()
        self.assertNotIn("secret-canary", str(caught.exception))
        self.assertIn("public metadata page", str(caught.exception))
        self.rows["UNRATE"]["source_url"] = "https://fred.stlouisfed.org/series/CPIAUCSL"
        self.assert_invalid("exact public metadata page")

    def test_every_nonmodel_candidate_and_exclusion_requires_a_reason(self):
        for sid in ("DCOILWTICO", "INDPRO"):
            old = self.rows[sid]["model_deferral_reason"]
            self.rows[sid]["model_deferral_reason"] = None
            self.assert_invalid("deferral reason")
            self.rows[sid]["model_deferral_reason"] = old
        self.contract["excluded_inputs"][0]["reason"] = ""
        self.assert_invalid("excluded input reason")

    def test_source_levels_and_three_distinct_monthly_cpi_identities(self):
        target = self.contract["target_policy"]
        self.assertEqual([(o["id"], o["lag_months"], o["units"]) for o in target["outputs"]],
                         [("CPIAUCSL_level", 0, "Index 1982-1984=100"),
                          ("CPIAUCSL_mom_fraction", 1, "fraction"),
                          ("CPIAUCSL_yoy_fraction", 12, "fraction")])
        self.rows["DCOILWTICO"]["transformation"] = "log"
        self.assert_invalid("preserve native units")
        self.rows["DCOILWTICO"]["transformation"] = "identity"
        self.rows["CPIAUCSL"]["seasonal_adjustment"] = "Not Seasonally Adjusted"
        self.assert_invalid("monthly SA index identity")

    def test_cpi_denominator_formula_availability_and_units_cannot_drift(self):
        original = copy.deepcopy(self.contract["target_policy"])
        for field, value in (("denominator", "previous_row"), ("target_fill", "forward_fill"),
                             ("derived_availability", "numerator_only"),
                             ("missing_or_zero_denominator", "zero"), ("cadence", "Q")):
            with self.subTest(field=field):
                self.contract["target_policy"] = copy.deepcopy(original)
                self.contract["target_policy"][field] = value
                self.assert_invalid("target_policy")
        for field, value in (("units", "percent"), ("lag_months", 1),
                             ("formula", "100 * (level[t] / level[t-k] - 1)"),
                             ("id", "CPIAUCSL_mom_fraction")):
            with self.subTest(output_field=field):
                self.contract["target_policy"] = copy.deepcopy(original)
                self.contract["target_policy"]["outputs"][2][field] = value
                self.assert_invalid("CPI output")

    def test_monthly_yoy_horizon_one_default_and_scientific_gates(self):
        target = self.contract["target_policy"]
        for field, value in (("horizon", 3), ("horizon", True), ("horizon_unit", "quarters"),
                             ("output_id", "CPIAUCSL_mom_fraction"), ("task", "N")):
            old = target["development_default"][field]
            target["development_default"][field] = value
            self.assert_invalid("development_default")
            target["development_default"][field] = old
        for flag in ("final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
                     "training_enabled", "inference_enabled"):
            for invalid in (True, 0):
                target[flag] = invalid
                self.assert_invalid("scientific authorization")
            target[flag] = False

    def test_macro_only_no_fallback_and_origin_availability_policies(self):
        for field, value in (("revenue_source", "sec"), ("wrds_enabled", True),
                             ("latest_vintage_fallback", True), ("synthetic_fallback", True),
                             ("corporate_targets", ["WMT"])):
            old = self.contract["workflow"][field]
            self.contract["workflow"][field] = value
            self.assert_invalid("workflow")
            self.contract["workflow"][field] = old
        for field, value in (("filter_before_aggregation", False), ("features", "fold_test_start_snapshot"),
                             ("effective_known_at", "observation_date"),
                             ("latest_value_order", "most_recent_revision"),
                             ("scoring_truth", "latest_revision")):
            old = self.contract["availability"][field]
            self.contract["availability"][field] = value
            self.assert_invalid("availability")
            self.contract["availability"][field] = old

    def test_qualification_and_staleness_do_not_claim_completed_checks(self):
        self.contract["qualification"]["metadata_check_is_source_qualification"] = True
        self.assert_invalid("do not establish")
        self.contract["qualification"]["metadata_check_is_source_qualification"] = False
        gates = self.contract["qualification"]["required_gates"]
        gates.remove("origin_coverage_and_eligible_labels")
        self.assert_invalid("qualification gates")
        gates.append("origin_coverage_and_eligible_labels")
        self.contract["qualification"]["staleness"]["action"] = "impute"
        self.assert_invalid("staleness")

    def test_loader_rejects_duplicate_json_keys_and_nonfinite_numbers(self):
        content = (LEGACY_ROOT / "config" / "alfred_series.json").read_text()
        duplicate = content.replace('"provider": "ALFRED"', '"provider": "ALFRED", "provider": "FRED"', 1)
        with self.assertRaisesRegex(SeriesConfigError, "duplicate object key"):
            self.load_with_registry_text(duplicate)
        for constant in ("NaN", "Infinity", "-Infinity", "1e999"):
            malformed = content.replace('"staleness_threshold_days": 90',
                                        f'"staleness_threshold_days": {constant}', 1)
            with self.subTest(constant=constant), self.assertRaisesRegex(SeriesConfigError, "nonfinite|finite JSON"):
                self.load_with_registry_text(malformed)

    def test_loader_reports_invalid_json_without_exposing_its_content(self):
        with self.assertRaisesRegex(SeriesConfigError, "Cannot read configuration") as caught:
            self.load_with_registry_text('{"secret-canary": broken}')
        self.assertNotIn("secret-canary", str(caught.exception))
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(SeriesConfigError, "Cannot read configuration"):
                load_series_config(LEGACY_ROOT)

    def test_digest_ignores_formatting_and_key_order_but_covers_both_configs(self):
        digest = canonical_config_digest(self.registry, self.contract)
        reordered = dict(reversed(list(self.registry.items())))
        reordered["series"][0] = dict(reversed(list(reordered["series"][0].items())))
        reformatted = json.loads(json.dumps(reordered, indent=7))
        self.assertEqual(canonical_config_digest(reformatted, self.contract), digest)
        self.assertEqual(len(digest), 64)
        self.rows["UNRATE"]["staleness_threshold_days"] += 1
        self.assertNotEqual(canonical_config_digest(self.registry, self.contract), digest)
        self.rows["UNRATE"]["staleness_threshold_days"] -= 1
        self.contract["selection"]["cadence_probes"].reverse()
        self.assertNotEqual(canonical_config_digest(self.registry, self.contract), digest)
        with self.assertRaisesRegex(SeriesConfigError, "finite JSON"):
            canonical_config_digest({"value": float("nan")}, self.contract)


if __name__ == "__main__":
    unittest.main()
