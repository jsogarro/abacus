"""Recorded benchmark panels: read back verified, refused when freeze, period, target or bytes differ."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from abacus_core.benchmarks.harness import comparison_table, headline_table
from abacus_core.benchmarks.tuning import FrozenConfig
from abacus_core.model.artefacts import (
    PANEL,
    PANEL_COLUMNS,
    PANEL_MANIFEST,
    StoredPanel,
    read_benchmark_freeze,
    read_panel,
    write_benchmark_freeze,
    write_panel,
)
from abacus_core.recorded_benchmarks import (
    RecordedBenchmarkError,
    RecordedBenchmarks,
    check_benchmark_freeze_matches_tuning,
    load_recorded_benchmark_freeze,
    load_recorded_benchmarks,
    validation_target_digest,
)
from abacus_core.tuning.freeze import BENCHMARK_IDS, BenchmarkFreeze, load_frozen
from abacus_core.tuning.freeze_build import benchmark_status_from_harness
from abacus_core.tuning.protocol import HORIZONS

COMMIT = "a" * 40
FREEZE = "c" * 64
FRAME_COLUMNS = ["fold_id", "h", "origin", "target_value", "forecast"]
RECORDED_ROOT = Path(__file__).resolve().parents[2] / "verification" / "6a-arm1-oos" / "root"
RECORDED_TUNING_FREEZE = Path(__file__).resolve().parents[2] / "verification" / "6a-freeze" / "freeze.json"
RECORDED_FREEZE = "04d35221aac91f2c7295c53b78af24917a3580a56dcbfdb2f43450931f2864fe"
MODELS = ("atkeson_ohanian", "bridge_regression", "matched_rw", "sarima_univariate", "seasonal_naive",
          "xgboost_full_pool")


def benchmark_configs(*, overrides=None):
    overrides = overrides or {}
    rows = []
    for idx, family in enumerate(BENCHMARK_IDS):
        for h in HORIZONS:
            default_cid = f"{family[0].upper()}{h}"
            default_hash = f"{idx + 1:x}" * 64
            cid, cfg_hash = overrides.get((family, h), (default_cid, default_hash))
            rows.append(FrozenConfig(family, h, cid, cfg_hash, 0.5 + idx))
    return rows


def tuning_freeze_from_configs(configs):
    by_key = {(c.family, c.h): c for c in configs}
    rows = tuple(
        BenchmarkFreeze.from_dict(row)
        for row in benchmark_status_from_harness(by_key)
    )
    return SimpleNamespace(benchmarks=rows)


def panel(origins, *, models=("matched_rw", "atkeson_ohanian"), fold_id=0, unscored_first=False):
    rows = [{"model_id": m, "case": "cpi_only", "arm": "arm1", "config_id": m, "fold_id": fold_id, "h": 6,
             "origin": pd.Timestamp(o), "target_value": 1.5 + i, "forecast": 0.25 + i + k,
             "scored": not (unscored_first and i == 0)}
            for k, m in enumerate(models) for i, o in enumerate(origins)]
    return pd.DataFrame(rows, columns=PANEL_COLUMNS)


def reference(fold_id):
    return pd.DataFrame({"fold_id": [fold_id], "h": [6], "scale": [0.8]})


class RecordedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))

    def write(self, period, *, freeze=FREEZE, **kwargs):
        origins, fold_id = {"validation": (("2005-01-31", "2005-02-28"), 0),
                            "test": (("2012-01-31", "2012-02-29"), 1)}[period]
        return write_panel(panel(origins, fold_id=fold_id, **kwargs), reference(fold_id), self.root,
                           name=f"benchmarks-{period}", period=period, code_commit=COMMIT, freeze_digest=freeze)

    def write_both(self):
        return self.write("validation"), self.write("test")

    def load(self, **kwargs):
        return load_recorded_benchmarks(self.root, **{"freeze_digest": FREEZE, **kwargs})

    def test_frame_combines_periods_in_harness_shape(self):
        self.write_both()
        frame = self.load().frame("matched_rw")
        self.assertEqual(list(frame.columns), FRAME_COLUMNS)
        self.assertEqual(frame["fold_id"].dtype, "int64")
        self.assertEqual(frame["h"].dtype, "int64")
        self.assertEqual(list(frame["fold_id"]), [0, 0, 1, 1])
        self.assertEqual(list(frame["origin"]), [pd.Timestamp(o) for o in
                                                 ("2005-01-31", "2005-02-28", "2012-01-31", "2012-02-29")])

    def test_scored_mask_and_digests(self):
        self.write("validation", unscored_first=True)
        self.write("test")
        recorded = self.load()
        self.assertEqual(list(recorded.scored("matched_rw")), [False, True, True, True])
        self.assertEqual(set(recorded.digests), {"validation", "test"})
        self.assertEqual(set(recorded.digests["test"]),
                         {"panel_digest", "mask_digest", "target_digest", "mase_reference_digest", "freeze_digest",
                          "code_commit"})

    def test_unknown_model_is_refused(self):
        self.write_both()
        with self.assertRaisesRegex(RecordedBenchmarkError, "model_id.*nope"):
            self.load().frame("nope")

    def test_wrong_freeze_digest_names_the_field(self):
        self.write_both()
        with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
            self.load(freeze_digest="d" * 64)

    def test_mixed_freeze_digests_across_periods_are_refused(self):
        self.write("validation", freeze="d" * 64)
        self.write("test")
        with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
            self.load()

    def test_validation_panel_recorded_before_any_freeze_is_accepted(self):
        self.write("validation", freeze=None)
        self.write("test")
        self.assertEqual(len(self.load().frame("matched_rw")), 4)

    def test_missing_period_directory_is_refused(self):
        self.write("test")
        with self.assertRaisesRegex(RecordedBenchmarkError, "validation"):
            self.load()

    def test_missing_file_is_refused(self):
        validation, _ = self.write_both()
        (validation / PANEL).unlink()
        with self.assertRaisesRegex(RecordedBenchmarkError, "validation"):
            self.load()

    def test_panel_stored_under_the_wrong_period_is_refused(self):
        self.write("validation")
        write_panel(panel(("2012-01-31",), fold_id=1), reference(1), self.root, name="benchmarks-test",
                    period="validation", code_commit=COMMIT, freeze_digest=FREEZE)
        with self.assertRaisesRegex(RecordedBenchmarkError, "period"):
            self.load()

    def test_mutated_panel_byte_is_refused(self):
        validation, _ = self.write_both()
        path = validation / PANEL
        path.write_bytes(path.read_bytes().replace(b"1.5", b"1.6", 1))
        with self.assertRaisesRegex(RecordedBenchmarkError, "validation"):
            self.load()

    def test_target_digest_must_match_when_given(self):
        self.write_both()
        manifest = json.loads((self.root / "panels" / "benchmarks-test" / PANEL_MANIFEST).read_text())
        self.assertEqual(len(self.load(target_digest=manifest["target_digest"]).frame("matched_rw")), 4)
        with self.assertRaisesRegex(RecordedBenchmarkError, "target_digest"):
            self.load(target_digest="e" * 64)

    def test_single_period_load(self):
        self.write("test")
        frame = self.load(periods=("test",)).frame("matched_rw")
        self.assertEqual(set(frame["fold_id"]), {1})

    def test_recorded_frames_score_identically_to_the_same_frames_passed_directly(self):
        models = ("matched_rw", "atkeson_ohanian")
        val_input = panel(("2005-01-31", "2005-02-28"), models=models, fold_id=0)
        test_input = panel(("2012-01-31", "2012-02-29"), models=models, fold_id=1)
        expected_panel = pd.concat([val_input, test_input], ignore_index=True)
        direct = {
            m: expected_panel.loc[expected_panel["model_id"] == m, FRAME_COLUMNS].reset_index(drop=True)
            for m in models
        }
        write_panel(val_input, reference(0), self.root, name="benchmarks-validation", period="validation",
                    code_commit=COMMIT, freeze_digest=FREEZE)
        write_panel(test_input, reference(1), self.root, name="benchmarks-test", period="test",
                    code_commit=COMMIT, freeze_digest=FREEZE)

        recorded = self.load()
        frames = {m: recorded.frame(m) for m in models}
        denominators = pd.DataFrame({"fold_id": [0, 1], "horizon_m": [6, 6], "mase_denominator": [0.8, 0.8]})
        kwargs = {"mase_denominators": denominators, "ao_model_id": "atkeson_ohanian"}
        table, common, missing = comparison_table(frames, **kwargs)
        table_direct, common_direct, missing_direct = comparison_table(direct, **kwargs)
        pd.testing.assert_frame_equal(table, table_direct)
        self.assertEqual((common, missing), (common_direct, missing_direct))
        pd.testing.assert_frame_equal(headline_table(frames, required=common, **kwargs),
                                      headline_table(direct, required=common, **kwargs))

        # A loader forecast mutation must break parity against the pre-serialization fixture inputs.
        mutated = {m: f.copy() for m, f in frames.items()}
        mutated["matched_rw"].loc[0, "forecast"] += 1.0
        mutated_table, _, _ = comparison_table(mutated, **kwargs)
        with self.assertRaises(AssertionError):
            pd.testing.assert_frame_equal(mutated_table, table_direct)
        with self.assertRaises(AssertionError):
            pd.testing.assert_frame_equal(headline_table(mutated, required=common, **kwargs),
                                          headline_table(direct, required=common, **kwargs))


    def test_matching_inline_frames_pass_the_audit_in_any_row_order(self):
        self.write_both()
        recorded = self.load()
        inline = {m: recorded.frame(m).iloc[::-1].reset_index(drop=True) for m in ("matched_rw", "atkeson_ohanian")}
        recorded.check_against_inline(inline)

    def test_a_perturbed_forecast_fails_the_audit_naming_the_model(self):
        self.write_both()
        recorded = self.load()
        inline = {m: recorded.frame(m) for m in ("matched_rw", "atkeson_ohanian")}
        inline["matched_rw"].loc[1, "forecast"] += 1e-9
        with self.assertRaisesRegex(RecordedBenchmarkError, "matched_rw.*forecast"):
            recorded.check_against_inline(inline)

    def test_a_missing_or_extra_row_fails_the_audit(self):
        self.write_both()
        recorded = self.load()
        short = {"matched_rw": recorded.frame("matched_rw").iloc[1:]}
        with self.assertRaisesRegex(RecordedBenchmarkError, "matched_rw.*rows"):
            recorded.check_against_inline(short)

    def test_nan_in_the_same_place_matches_and_in_another_place_does_not(self):
        self.write_both()
        recorded = self.load()
        inline = {"matched_rw": recorded.frame("matched_rw")}
        recorded.panel.loc[recorded.panel["model_id"] == "matched_rw", "target_value"] = float("nan")
        with self.assertRaisesRegex(RecordedBenchmarkError, "target_value"):
            recorded.check_against_inline(inline)
        inline["matched_rw"]["target_value"] = float("nan")
        recorded.check_against_inline(inline)

    def test_load_returns_mase_references_from_same_single_verified_read(self):
        self.write("validation", freeze=None)
        self.write("test")
        seen_reads: list[tuple[Path, str | None, StoredPanel]] = []
        real_read = read_panel

        def spy_read(path, *, freeze_digest):
            stored = real_read(path, freeze_digest=freeze_digest)
            seen_reads.append((path, freeze_digest, stored))
            return stored

        with mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=spy_read):
            recorded = self.load()

        self.assertEqual(len(seen_reads), 2)
        self.assertEqual(set(recorded.mase_references), {"validation", "test"})
        self.assertIs(recorded.mase_references["validation"], seen_reads[0][2].mase_reference)
        self.assertIs(recorded.mase_references["test"], seen_reads[1][2].mase_reference)
        pd.testing.assert_frame_equal(recorded.mase_references["validation"], reference(0))
        pd.testing.assert_frame_equal(recorded.mase_references["test"], reference(1))

    def test_revalidates_period_and_pinned_target_on_stored_manifest_from_read_panel(self):
        self.write("validation", freeze=None)
        self.write("test")
        test_dir = self.root / "panels" / "benchmarks-test"
        real_val = read_panel(self.root / "panels" / "benchmarks-validation", freeze_digest=None)
        real_test = read_panel(test_dir, freeze_digest=FREEZE)
        pinned_target = str(real_test.manifest["target_digest"])

        def swapped_period(path, *, freeze_digest):
            if path == test_dir:
                return StoredPanel(real_test.panel, real_test.mase_reference, {**real_test.manifest, "period": "validation"})
            return real_val

        with (
            mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=swapped_period),
            self.assertRaisesRegex(RecordedBenchmarkError, "period"),
        ):
            self.load()

        def swapped_target(path, *, freeze_digest):
            if path == test_dir:
                return StoredPanel(
                    real_test.panel, real_test.mase_reference, {**real_test.manifest, "target_digest": "f" * 64},
                )
            return real_val

        with (
            mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=swapped_target),
            self.assertRaisesRegex(RecordedBenchmarkError, "target_digest"),
        ):
            self.load(target_digest=pinned_target)

        def swapped_freeze(path, *, freeze_digest):
            if path == test_dir:
                return StoredPanel(
                    real_test.panel, real_test.mase_reference, {**real_test.manifest, "freeze_digest": "9" * 64},
                )
            return real_val

        with (
            mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=swapped_freeze),
            self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"),
        ):
            self.load()


class BenchmarkFreezeMatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp))

    def _write_valid_root(self, name, configs):
        root = self.tmp / name
        root.mkdir()
        write_benchmark_freeze(root, configs)
        stored_freeze = read_benchmark_freeze(root)
        write_panel(
            panel(("2005-01-31", "2005-02-28"), fold_id=0), reference(0), root,
            name="benchmarks-validation", period="validation", code_commit=COMMIT, freeze_digest=None,
        )
        write_panel(
            panel(("2012-01-31", "2012-02-29"), fold_id=1), reference(1), root,
            name="benchmarks-test", period="test", code_commit=COMMIT, freeze_digest=stored_freeze.digest,
        )
        return root, stored_freeze

    def test_two_internally_valid_roots_differing_by_one_winner_candidate_id_refuses_mismatch(self):
        configs_a = benchmark_configs()
        configs_b = benchmark_configs(overrides={("sarima", 6): ("S99", "1" * 64)})
        root_a, freeze_a = self._write_valid_root("root_a", configs_a)
        root_b, freeze_b = self._write_valid_root("root_b", configs_b)
        tuning_freeze = tuning_freeze_from_configs(configs_a)

        recorded = load_recorded_benchmarks(
            root_a, freeze_digest=freeze_a.digest, periods=("validation", "test"), tuning_freeze=tuning_freeze,
        )
        self.assertEqual(len(recorded.frame("matched_rw")), 4)

        with (
            mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=AssertionError("must not read panels")),
            self.assertRaisesRegex(RecordedBenchmarkError, r"sarima.*6.*S99.*S6"),
        ):
            load_recorded_benchmarks(
                root_b, freeze_digest=freeze_b.digest, periods=("validation", "test"), tuning_freeze=tuning_freeze,
            )

    def test_two_internally_valid_roots_differing_by_one_winner_config_hash_refuses_mismatch(self):
        configs_a = benchmark_configs()
        configs_b = benchmark_configs(overrides={("xgboost", 12): ("X12", "f" * 64)})
        root_a, freeze_a = self._write_valid_root("root_a", configs_a)
        root_b, freeze_b = self._write_valid_root("root_b", configs_b)
        tuning_freeze = tuning_freeze_from_configs(configs_a)

        recorded = load_recorded_benchmarks(
            root_a, freeze_digest=freeze_a.digest, periods=("validation", "test"), tuning_freeze=tuning_freeze,
        )
        self.assertEqual(len(recorded.frame("matched_rw")), 4)

        with self.assertRaisesRegex(RecordedBenchmarkError, r"xgboost.*12.*" + "f" * 12):
            load_recorded_benchmarks(
                root_b, freeze_digest=freeze_b.digest, periods=("validation", "test"), tuning_freeze=tuning_freeze,
            )

    def test_benchmark_freeze_edge_cases_fail_closed(self):
        configs = benchmark_configs()
        by_key = {(c.family, c.h): c for c in configs}
        tuning_freeze = tuning_freeze_from_configs(configs)
        check_benchmark_freeze_matches_tuning(by_key, tuning_freeze)

        # Missing one winner (selected vs not_evaluated).
        short_configs = {k: v for k, v in by_key.items() if k != ("bridge", 1)}
        with self.assertRaisesRegex(RecordedBenchmarkError, r"bridge.*1"):
            check_benchmark_freeze_matches_tuning(short_configs, tuning_freeze)

        # Extra unexpected (family, h) in harness configs.
        extra_configs = {**by_key, ("bridge", 24): FrozenConfig("bridge", 24, "B24", "a" * 64, 1.0)}
        with self.assertRaisesRegex(RecordedBenchmarkError, r"unexpected.*bridge.*24"):
            check_benchmark_freeze_matches_tuning(extra_configs, tuning_freeze)

        # Empty tuning freeze benchmarks.
        with self.assertRaisesRegex(RecordedBenchmarkError, "benchmarks"):
            check_benchmark_freeze_matches_tuning(by_key, SimpleNamespace(benchmarks=()))

        # Missing row in tuning freeze benchmarks.
        with self.assertRaisesRegex(RecordedBenchmarkError, "missing"):
            check_benchmark_freeze_matches_tuning(by_key, SimpleNamespace(benchmarks=tuning_freeze.benchmarks[:-1]))

        # Duplicate row in tuning freeze benchmarks.
        with self.assertRaisesRegex(RecordedBenchmarkError, "repeats"):
            check_benchmark_freeze_matches_tuning(
                by_key, SimpleNamespace(benchmarks=(*tuning_freeze.benchmarks, tuning_freeze.benchmarks[0])),
            )

        # Mismatched freeze_digest vs root/benchmarks/freeze.json when tuning_freeze is supplied.
        root_a, _ = self._write_valid_root("root_mismatch_digest", configs)
        with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
            load_recorded_benchmarks(
                root_a, freeze_digest="0" * 64, periods=("validation", "test"), tuning_freeze=tuning_freeze,
            )

    def test_agreeing_not_evaluated_freeze_refuses_scored_tuned_test_row(self):
        configs = [c for c in benchmark_configs() if (c.family, c.h) != ("sarima", 6)]
        tuning_freeze = tuning_freeze_from_configs(configs)
        root = self.tmp / "root_not_evaluated_scored"
        root.mkdir()
        write_benchmark_freeze(root, configs)
        stored_freeze = read_benchmark_freeze(root)
        # Confirm both internally consistent freeze records agree on ("sarima", 6) being not_evaluated.
        check_benchmark_freeze_matches_tuning(stored_freeze.configs, tuning_freeze)

        val_panel = panel(("2005-01-31", "2005-02-28"), models=("matched_rw", "sarima_univariate"), fold_id=0)
        test_panel = panel(("2012-01-31", "2012-02-29"), models=("matched_rw", "sarima_univariate"), fold_id=1)
        write_panel(val_panel, reference(0), root, name="benchmarks-validation", period="validation",
                    code_commit=COMMIT, freeze_digest=None)
        write_panel(test_panel, reference(1), root, name="benchmarks-test", period="test",
                    code_commit=COMMIT, freeze_digest=stored_freeze.digest)

        with self.assertRaisesRegex(RecordedBenchmarkError, r"sarima_univariate.*sarima.*6.*not_evaluated"):
            load_recorded_benchmarks(
                root, freeze_digest=stored_freeze.digest, periods=("validation", "test"), tuning_freeze=tuning_freeze,
            )
        with self.assertRaisesRegex(RecordedBenchmarkError, r"sarima_univariate.*sarima.*6.*not_evaluated"):
            load_recorded_benchmarks(
                root, freeze_digest=stored_freeze.digest, periods=("test",), tuning_freeze=tuning_freeze,
            )

        # Direct check covers both harness and catalogue model_id names across all three tuned families.
        for family, model_ids in (
            ("sarima", ("sarima_univariate", "sarima")),
            ("xgboost", ("xgboost_full_pool", "xgboost")),
            ("bridge", ("bridge_regression", "bridge")),
        ):
            fam_configs = [c for c in benchmark_configs() if (c.family, c.h) != (family, 6)]
            fam_by_key = {(c.family, c.h): c for c in fam_configs}
            fam_tuning = tuning_freeze_from_configs(fam_configs)
            for model_id in model_ids:
                with self.subTest(family=family, model_id=model_id):
                    scored_panel = panel(("2012-01-31",), models=("matched_rw", model_id), fold_id=1)
                    with self.assertRaisesRegex(RecordedBenchmarkError, rf"{model_id}.*{family}.*6.*not_evaluated"):
                        check_benchmark_freeze_matches_tuning(fam_by_key, fam_tuning, panel=scored_panel)

    def test_agreeing_not_evaluated_freeze_allows_unscored_test_rows_and_validation_rows(self):
        configs = [c for c in benchmark_configs() if (c.family, c.h) != ("sarima", 6)]
        tuning_freeze = tuning_freeze_from_configs(configs)
        root = self.tmp / "root_not_evaluated_unscored"
        root.mkdir()
        write_benchmark_freeze(root, configs)
        stored_freeze = read_benchmark_freeze(root)

        val_panel = panel(("2005-01-31", "2005-02-28"), models=("matched_rw", "sarima_univariate"), fold_id=0)
        test_panel = panel(
            ("2012-01-31", "2012-02-29"),
            models=("matched_rw", "sarima_univariate", "xgboost_full_pool"),
            fold_id=1,
        )
        test_panel.loc[test_panel["model_id"] == "sarima_univariate", "scored"] = False
        write_panel(val_panel, reference(0), root, name="benchmarks-validation", period="validation",
                    code_commit=COMMIT, freeze_digest=None)
        write_panel(test_panel, reference(1), root, name="benchmarks-test", period="test",
                    code_commit=COMMIT, freeze_digest=stored_freeze.digest)

        # Validation-only accepts scored sarima_univariate h=6 rows even when ("sarima", 6) is not_evaluated.
        val_only = load_recorded_benchmarks(
            root, freeze_digest=stored_freeze.digest, periods=("validation",), tuning_freeze=tuning_freeze,
        )
        self.assertEqual(len(val_only.frame("sarima_univariate")), 2)

        # Validation + test accepts scored validation rows when all test rows for ("sarima", 6) are unscored.
        both = load_recorded_benchmarks(
            root, freeze_digest=stored_freeze.digest, periods=("validation", "test"), tuning_freeze=tuning_freeze,
        )
        self.assertEqual(list(both.scored("sarima_univariate")), [True, True, False, False])

        # Malformed panel inputs and out-of-freeze horizons fail closed.
        by_key = stored_freeze.configs
        bad_scored = test_panel.copy()
        bad_scored["scored"] = bad_scored["scored"].astype(int)
        with self.assertRaisesRegex(RecordedBenchmarkError, "boolean"):
            check_benchmark_freeze_matches_tuning(by_key, tuning_freeze, panel=bad_scored)

        with self.assertRaisesRegex(RecordedBenchmarkError, "columns"):
            check_benchmark_freeze_matches_tuning(by_key, tuning_freeze, panel=test_panel[["model_id", "h"]])

        unknown_h = panel(("2012-01-31",), models=("sarima_univariate",), fold_id=1)
        unknown_h["h"] = 24
        with self.assertRaisesRegex(RecordedBenchmarkError, r"sarima_univariate.*sarima.*24"):
            check_benchmark_freeze_matches_tuning(by_key, tuning_freeze, panel=unknown_h)


class CheckMaseDenominatorsTests(unittest.TestCase):
    def _recorded(self, refs):
        return RecordedBenchmarks(panel(("2005-01-31",), fold_id=0), {}, refs)

    def _frames(self, fold_ids=(0, 1)):
        rows = [{"fold_id": fid, "h": 6, "origin": pd.Timestamp("2005-01-31"), "target_value": 1.0, "forecast": 1.5}
                for fid in fold_ids]
        return {"matched_rw": pd.DataFrame(rows)}

    def _local_mase(self, pairs):
        return pd.DataFrame([{"fold_id": f, "horizon_m": h, "mase_denominator": s} for f, h, s in pairs])

    def test_accepts_matching_active_keys_within_tolerance_and_ignores_inactive_keys(self):
        ref = pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "scale": [0.8, 1.2]})
        recorded = self._recorded({"validation": ref})
        local = self._local_mase([(0, 6, 0.8 + 5e-13), (1, 6, 1.2), (2, 6, 99.0), (3, 12, 99.0)])
        recorded.check_mase_denominators("validation", self._frames((0, 1)), (), local)

    def test_rejects_active_scale_drift_above_tolerance(self):
        ref = pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "scale": [0.8, 1.2]})
        recorded = self._recorded({"validation": ref})
        local = self._local_mase([(0, 6, 0.8), (1, 6, 1.2 + 1e-9)])
        with self.assertRaisesRegex(RecordedBenchmarkError, r"validation.*mase_denominators.*\(1, 6\)"):
            recorded.check_mase_denominators("validation", self._frames((0, 1)), (), local)

    def test_rejects_missing_extra_duplicate_and_nonpositive_scales(self):
        ref = pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "scale": [0.8, 1.2]})
        recorded = self._recorded({"validation": ref})
        frames = self._frames((0, 1))
        good_local = self._local_mase([(0, 6, 0.8), (1, 6, 1.2)])

        # Missing period in mase_references
        with self.assertRaisesRegex(RecordedBenchmarkError, r"test.*mase_reference.*missing"):
            recorded.check_mase_denominators("test", frames, (), good_local)

        # Bad columns in recorded mase_reference
        bad_ref_cols = self._recorded({"validation": pd.DataFrame({"fold_id": [0], "h": [6]})})
        with self.assertRaisesRegex(RecordedBenchmarkError, "columns"):
            bad_ref_cols.check_mase_denominators("validation", frames, (), good_local)

        # Duplicate key in recorded mase_reference
        dup_ref = self._recorded({"validation": pd.DataFrame({"fold_id": [0, 0], "h": [6, 6], "scale": [0.8, 0.8]})})
        with self.assertRaisesRegex(RecordedBenchmarkError, "repeats"):
            dup_ref.check_mase_denominators("validation", frames, (), good_local)

        # Missing columns in local mase_denominators
        with self.assertRaisesRegex(RecordedBenchmarkError, "missing required columns"):
            recorded.check_mase_denominators("validation", frames, (), pd.DataFrame({"fold_id": [0], "h": [6]}))

        # Duplicate key in local mase_denominators
        dup_local = self._local_mase([(0, 6, 0.8), (0, 6, 0.8), (1, 6, 1.2)])
        with self.assertRaisesRegex(RecordedBenchmarkError, "repeats"):
            recorded.check_mase_denominators("validation", frames, (), dup_local)

        # Missing active scale (including one coming only from required)
        short_local = self._local_mase([(0, 6, 0.8)])
        with self.assertRaisesRegex(RecordedBenchmarkError, r"missing active.*\(1, 6\)"):
            recorded.check_mase_denominators(
                "validation", self._frames((0,)), ((1, 6, pd.Timestamp("2005-02-28")),), short_local,
            )

        # Extra key in recorded mase_reference
        extra_ref = self._recorded({
            "validation": pd.DataFrame({"fold_id": [0, 1, 2], "h": [6, 6, 6], "scale": [0.8, 1.2, 1.5]}),
        })
        with self.assertRaisesRegex(RecordedBenchmarkError, "do not match recorded mase_reference"):
            extra_ref.check_mase_denominators("validation", frames, (), good_local)

        # Non-positive local scale
        zero_local = self._local_mase([(0, 6, 0.8), (1, 6, 0.0)])
        with self.assertRaisesRegex(RecordedBenchmarkError, "finite and positive"):
            recorded.check_mase_denominators("validation", frames, (), zero_local)

        # Non-positive recorded scale
        neg_ref = self._recorded({"validation": pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "scale": [0.8, -1.0]})})
        with self.assertRaisesRegex(RecordedBenchmarkError, "finite and positive"):
            neg_ref.check_mase_denominators("validation", frames, (), good_local)

        # NaN local scale
        nan_local = self._local_mase([(0, 6, 0.8), (1, 6, np.nan)])
        with self.assertRaisesRegex(RecordedBenchmarkError, "missing active|finite and positive"):
            recorded.check_mase_denominators("validation", frames, (), nan_local)


class RealRecordedRootTests(unittest.TestCase):
    def test_real_arm1_panels_load_and_verify(self):
        recorded = load_recorded_benchmarks(RECORDED_ROOT, freeze_digest=RECORDED_FREEZE)
        self.assertEqual(recorded.digests["test"]["freeze_digest"], RECORDED_FREEZE)
        self.assertEqual(set(recorded.mase_references), {"validation", "test"})
        test_rows = 0
        for model in MODELS:
            frame = recorded.frame(model)
            self.assertEqual(list(frame.columns), FRAME_COLUMNS)
            test_rows += int((frame["origin"] >= "2010-01-01").sum())
        self.assertEqual(test_rows, 4608)
        self.assertEqual(len(recorded.scored("sarima_univariate")), len(recorded.frame("sarima_univariate")))

    def test_real_arm1_panels_verify_against_committed_tuning_freeze(self):
        freeze_record = load_frozen(RECORDED_TUNING_FREEZE)
        recorded = load_recorded_benchmarks(
            RECORDED_ROOT, freeze_digest=RECORDED_FREEZE, tuning_freeze=freeze_record,
        )
        self.assertEqual(len(recorded.frame("sarima_univariate")), (4608 + 2736) // 6)

        wrong_entry = BenchmarkFreeze(
            benchmark_id=freeze_record.benchmarks[0].benchmark_id,
            horizon=freeze_record.benchmarks[0].horizon,
            status="selected",
            candidate_id="S99",
            detail=freeze_record.benchmarks[0].detail,
            results_digest=freeze_record.benchmarks[0].results_digest,
        )
        mismatched_freeze = SimpleNamespace(benchmarks=(wrong_entry, *freeze_record.benchmarks[1:]))
        with self.assertRaisesRegex(RecordedBenchmarkError, "S99"):
            load_recorded_benchmarks(
                RECORDED_ROOT, freeze_digest=RECORDED_FREEZE, tuning_freeze=mismatched_freeze,
            )

    def test_real_root_refuses_another_freeze(self):
        with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
            load_recorded_benchmarks(RECORDED_ROOT, freeze_digest="0" * 64)


class ReplayCarryoverTests(unittest.TestCase):
    """T7: compute target_digest from current data, verify recorded root, and carry freeze rows without refitting."""

    @staticmethod
    def _real_validation_bundle():
        from abacus_core.arm1_graph import rolling_folds_for_horizon
        from abacus_core.temporal import first_disclosed, validate_events
        from abacus_core.timing import VALIDATION_LABEL_BOUND
        from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID

        master_csv = RECORDED_ROOT.parents[2] / "data" / "derived-v5" / "master_events.csv"
        raw = pd.read_csv(
            master_csv,
            usecols=["series", "period_start", "period_end", "known_at", "value", "version", "state"],
            low_memory=False,
        )
        cpi = raw.loc[raw["series"].eq("CPIAUCNS") & raw["state"].eq("finite") & raw["value"].notna()].copy()
        cpi["period_start"] = pd.to_datetime(cpi["period_start"])
        cpi["period_end"] = pd.to_datetime(cpi["period_end"])
        cpi["known_at"] = pd.to_datetime(cpi["known_at"])
        truth = first_disclosed(
            validate_events(cpi[["series", "period_start", "period_end", "known_at", "value", "version"]])
        )
        truth = truth.set_index("period_end").sort_index()
        month_ends = pd.date_range("1990-01-31", periods=432, freq="ME")
        grid = pd.PeriodIndex(month_ends, freq="M")
        log_cpi = pd.Series(
            [float(np.log(truth.loc[ts, "value"])) if ts in truth.index else float("nan") for ts in month_ends],
            index=grid,
            dtype="float64",
        )
        folds = {h: tuple(rolling_folds_for_horizon(month_ends, h)[:FIRST_TEST_FOLD_ID]) for h in HORIZONS}
        inputs = SimpleNamespace(
            levels=pd.DataFrame({"CPIAUCNS": log_cpi}, index=grid),
            cpi_node="CPIAUCNS",
            folds=folds,
            label_bound=VALIDATION_LABEL_BOUND,
        )
        return SimpleNamespace(inputs=inputs)

    def _copy_recorded_root(self) -> Path:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(root))
        shutil.copytree(RECORDED_ROOT / "benchmarks", root / "benchmarks")
        shutil.copytree(RECORDED_ROOT / "panels", root / "panels", ignore=shutil.ignore_patterns("stgnn"))
        return root

    def _forbid_benchmark_fits(self):
        return (
            mock.patch("abacus_core.benchmarks.bridge_baseline.bridge_benchmark", side_effect=AssertionError("fitted")),
            mock.patch("abacus_core.benchmarks.sarima_baseline.SARIMABenchmark.fit", side_effect=AssertionError("fitted")),
            mock.patch("abacus_core.benchmarks.xgboost_baseline.FullPoolXGBoostBenchmark.fit", side_effect=AssertionError("fitted")),
        )

    def test_validation_target_digest_matches_recorded_panel_from_current_data(self):
        bundle = self._real_validation_bundle()
        computed = validation_target_digest(bundle)
        recorded_manifest = json.loads(
            (RECORDED_ROOT / "panels" / "benchmarks-validation" / PANEL_MANIFEST).read_text(encoding="utf-8")
        )
        self.assertEqual(computed, recorded_manifest["target_digest"])

        bumped_levels = bundle.inputs.levels.copy()
        bumped_levels.iloc[120, 0] += 1e-6
        bumped = SimpleNamespace(inputs=SimpleNamespace(**{**bundle.inputs.__dict__, "levels": bumped_levels}))
        self.assertNotEqual(validation_target_digest(bumped), computed)

        period_bound = SimpleNamespace(
            inputs=SimpleNamespace(**{**bundle.inputs.__dict__, "label_bound": pd.Period("2009-12", freq="M")})
        )
        self.assertEqual(validation_target_digest(period_bound), computed)

    def test_validation_target_digest_pins_validation_alongside_test_and_refuses_invalid(self):
        val_manifest = json.loads(
            (RECORDED_ROOT / "panels" / "benchmarks-validation" / PANEL_MANIFEST).read_text(encoding="utf-8")
        )
        test_manifest = json.loads(
            (RECORDED_ROOT / "panels" / "benchmarks-test" / PANEL_MANIFEST).read_text(encoding="utf-8")
        )
        recorded = load_recorded_benchmarks(
            RECORDED_ROOT,
            freeze_digest=RECORDED_FREEZE,
            periods=("validation", "test"),
            target_digest=test_manifest["target_digest"],
            validation_target_digest=val_manifest["target_digest"],
        )
        self.assertEqual(len(recorded.frame("sarima_univariate")), (4608 + 2736) // 6)

        with self.assertRaisesRegex(RecordedBenchmarkError, "target_digest"):
            load_recorded_benchmarks(
                RECORDED_ROOT,
                freeze_digest=RECORDED_FREEZE,
                periods=("validation", "test"),
                validation_target_digest="0" * 64,
            )
        with self.assertRaisesRegex(RecordedBenchmarkError, "validation_target_digest"):
            load_recorded_benchmarks(
                RECORDED_ROOT,
                freeze_digest=RECORDED_FREEZE,
                periods=("validation",),
                target_digest=val_manifest["target_digest"],
                validation_target_digest=val_manifest["target_digest"],
            )
        with self.assertRaisesRegex(RecordedBenchmarkError, "validation_target_digest"):
            load_recorded_benchmarks(
                RECORDED_ROOT,
                freeze_digest=RECORDED_FREEZE,
                periods=("test",),
                validation_target_digest=val_manifest["target_digest"],
            )
        with self.assertRaisesRegex(RecordedBenchmarkError, "validation_target_digest"):
            load_recorded_benchmarks(
                RECORDED_ROOT,
                freeze_digest=RECORDED_FREEZE,
                periods=("validation", "test"),
                validation_target_digest="",
            )

    def test_load_recorded_benchmark_freeze_carries_exact_v1_rows_and_replays_cleanly(self):
        computed_target = validation_target_digest(self._real_validation_bundle())
        v1_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        expected_v1 = v1_freeze.benchmarks
        p1, p2, p3 = self._forbid_benchmark_fits()
        with p1, p2, p3:
            carried = load_recorded_benchmark_freeze(
                RECORDED_ROOT, target_digest=computed_target, tuning_freeze=v1_freeze,
            )
        self.assertEqual(len(carried), 12)
        self.assertEqual(carried, expected_v1)
        self.assertEqual([row.to_dict() for row in carried], [row.to_dict() for row in expected_v1])

        check_benchmark_freeze_matches_tuning(
            read_benchmark_freeze(RECORDED_ROOT).configs,
            SimpleNamespace(benchmarks=carried),
        )
        replayed = load_recorded_benchmarks(
            RECORDED_ROOT,
            freeze_digest=RECORDED_FREEZE,
            periods=("validation", "test"),
            validation_target_digest=computed_target,
            tuning_freeze=SimpleNamespace(benchmarks=carried),
        )
        self.assertEqual(len(replayed.frame("sarima_univariate")), (4608 + 2736) // 6)

    def test_load_recorded_benchmark_freeze_requires_tuning_freeze(self):
        computed_target = validation_target_digest(self._real_validation_bundle())
        with self.assertRaises(TypeError):
            load_recorded_benchmark_freeze(RECORDED_ROOT, target_digest=computed_target)  # type: ignore[call-arg]
        with self.assertRaisesRegex(RecordedBenchmarkError, "tuning_freeze"):
            load_recorded_benchmark_freeze(
                RECORDED_ROOT, target_digest=computed_target, tuning_freeze=None,  # type: ignore[arg-type]
            )

    def test_load_recorded_benchmark_freeze_refuses_tampering_without_refit(self):
        computed_target = validation_target_digest(self._real_validation_bundle())
        v1_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        p1, p2, p3 = self._forbid_benchmark_fits()
        with p1, p2, p3:
            with self.subTest("altered_validation_panel_byte"):
                bad_val = self._copy_recorded_root()
                val_csv = bad_val / "panels" / "benchmarks-validation" / PANEL
                val_csv.write_bytes(val_csv.read_bytes().replace(b"7.09", b"7.19", 1))
                with self.assertRaises(RecordedBenchmarkError):
                    load_recorded_benchmark_freeze(
                        bad_val, target_digest=computed_target, tuning_freeze=v1_freeze,
                    )

            with self.subTest("altered_test_panel_byte"):
                bad_test = self._copy_recorded_root()
                test_csv = bad_test / "panels" / "benchmarks-test" / PANEL
                test_csv.write_bytes(test_csv.read_bytes().replace(b"0.29", b"0.39", 1))
                with self.assertRaises(RecordedBenchmarkError):
                    load_recorded_benchmark_freeze(
                        bad_test, target_digest=computed_target, tuning_freeze=v1_freeze,
                    )

            with self.subTest("wrong_freeze_digest_from_altered_freeze_json"):
                bad_freeze = self._copy_recorded_root()
                freeze_file = bad_freeze / "benchmarks" / "freeze.json"
                rows = json.loads(freeze_file.read_text(encoding="utf-8"))
                rows[0]["pooled_mse"] += 1.0
                freeze_file.write_text(json.dumps(rows, sort_keys=True) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
                    load_recorded_benchmark_freeze(
                        bad_freeze, target_digest=computed_target, tuning_freeze=v1_freeze,
                    )

            with (
                self.subTest("wrong_explicit_freeze_digest"),
                self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"),
            ):
                load_recorded_benchmark_freeze(
                    RECORDED_ROOT,
                    target_digest=computed_target,
                    tuning_freeze=v1_freeze,
                    freeze_digest="0" * 64,
                )

            with (
                self.subTest("wrong_target_digest"),
                self.assertRaisesRegex(RecordedBenchmarkError, "target_digest"),
            ):
                load_recorded_benchmark_freeze(
                    RECORDED_ROOT, target_digest="e" * 64, tuning_freeze=v1_freeze,
                )

            with (
                self.subTest("empty_target_digest"),
                self.assertRaisesRegex(RecordedBenchmarkError, "target_digest"),
            ):
                load_recorded_benchmark_freeze(
                    RECORDED_ROOT, target_digest="", tuning_freeze=v1_freeze,
                )

    def test_load_recorded_benchmark_freeze_refuses_consistently_resealed_foreign_root(self):
        v1_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        resealed = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(resealed))
        real_configs = read_benchmark_freeze(RECORDED_ROOT).configs
        swapped = [
            FrozenConfig("sarima", 6, "S99", "f" * 64, 1.23) if (fam, h) == ("sarima", 6) else cfg
            for (fam, h), cfg in real_configs.items()
        ]
        write_benchmark_freeze(resealed, swapped)
        resealed_freeze = read_benchmark_freeze(resealed)
        val_panel = panel(("2005-01-31", "2005-02-28"), fold_id=0)
        test_panel = panel(("2012-01-31", "2012-02-29"), fold_id=1)
        val_dir = write_panel(
            val_panel, reference(0), resealed,
            name="benchmarks-validation", period="validation", code_commit=COMMIT, freeze_digest=None,
        )
        write_panel(
            test_panel, reference(1), resealed,
            name="benchmarks-test", period="test", code_commit=COMMIT, freeze_digest=resealed_freeze.digest,
        )
        val_target = json.loads((val_dir / PANEL_MANIFEST).read_text(encoding="utf-8"))["target_digest"]

        with (
            mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=AssertionError("must not read panels")),
            self.assertRaisesRegex(RecordedBenchmarkError, r"S99|does not match"),
        ):
            load_recorded_benchmark_freeze(resealed, target_digest=val_target, tuning_freeze=v1_freeze)

    def test_validation_target_digest_raises_for_missing_endpoint_misaligned_grid_and_empty_rows(self):
        bundle = self._real_validation_bundle()

        with self.subTest("missing_endpoint_on_grid"):
            short_levels = bundle.inputs.levels.iloc[:235]
            short_bundle = SimpleNamespace(inputs=SimpleNamespace(**{**bundle.inputs.__dict__, "levels": short_levels}))
            with self.assertRaisesRegex(RecordedBenchmarkError, r"no t\+h endpoint on the bundle grid"):
                validation_target_digest(short_bundle)

        with self.subTest("misaligned_grid"):
            shifted_levels = bundle.inputs.levels.copy()
            shifted_levels.index = shifted_levels.index + 1
            shifted_bundle = SimpleNamespace(
                inputs=SimpleNamespace(**{**bundle.inputs.__dict__, "levels": shifted_levels})
            )
            with self.assertRaisesRegex(RecordedBenchmarkError, r"does not match grid"):
                validation_target_digest(shifted_bundle)

        with self.subTest("no_scoreable_validation_targets"):
            empty_bundle = SimpleNamespace(
                inputs=SimpleNamespace(**{**bundle.inputs.__dict__, "label_bound": "1999-12"})
            )
            with self.assertRaisesRegex(RecordedBenchmarkError, r"no scoreable validation targets"):
                validation_target_digest(empty_bundle)

    def test_load_recorded_benchmark_freeze_covers_every_raise_branch(self):
        computed_target = validation_target_digest(self._real_validation_bundle())
        v1_freeze = load_frozen(RECORDED_TUNING_FREEZE)

        with (
            self.subTest("periods_without_validation"),
            self.assertRaisesRegex(RecordedBenchmarkError, r"periods must include 'validation'"),
        ):
            load_recorded_benchmark_freeze(
                RECORDED_ROOT,
                target_digest=computed_target,
                tuning_freeze=v1_freeze,
                periods=("test",),
            )

        with self.subTest("missing_benchmark_freeze_file"):
            empty_dir = Path(tempfile.mkdtemp())
            self.addCleanup(lambda: shutil.rmtree(empty_dir))
            with self.assertRaisesRegex(RecordedBenchmarkError, r"benchmark freeze at .* does not verify"):
                load_recorded_benchmark_freeze(
                    empty_dir, target_digest=computed_target, tuning_freeze=v1_freeze,
                )

        with self.subTest("invalid_harness_schema_row"):
            from abacus_core.model.artefacts import StoredFreeze

            bad_stored = StoredFreeze(
                configs={("sarima", 1): FrozenConfig("sarima", 1, "S1", "not-a-sha256", 1.0)},
                digest="a" * 64,
            )
            with (
                mock.patch("abacus_core.recorded_benchmarks.read_benchmark_freeze", return_value=bad_stored),
                self.assertRaisesRegex(RecordedBenchmarkError, r"benchmark freeze at .* does not verify"),
            ):
                load_recorded_benchmark_freeze(
                    RECORDED_ROOT, target_digest=computed_target, tuning_freeze=v1_freeze,
                )

        with self.subTest("detail_mismatch_refused_even_when_winners_and_hashes_match"):
            altered_detail_rows = tuple(
                BenchmarkFreeze(
                    benchmark_id=row.benchmark_id,
                    horizon=row.horizon,
                    status=row.status,
                    candidate_id=row.candidate_id,
                    detail="different detail" if idx == 0 else row.detail,
                    results_digest=row.results_digest,
                )
                for idx, row in enumerate(v1_freeze.benchmarks)
            )
            with self.assertRaisesRegex(RecordedBenchmarkError, r"does not match the v1 tuning freeze's benchmark rows"):
                load_recorded_benchmark_freeze(
                    RECORDED_ROOT,
                    target_digest=computed_target,
                    tuning_freeze=SimpleNamespace(benchmarks=altered_detail_rows),
                )


if __name__ == "__main__":
    unittest.main()
