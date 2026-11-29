"""Recorded benchmark panels: read back verified, refused when freeze, period, target or bytes differ."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from abacus_core.benchmarks.harness import comparison_table, headline_table
from abacus_core.model.artefacts import PANEL, PANEL_COLUMNS, PANEL_MANIFEST, write_panel
from abacus_core.recorded_benchmarks import RecordedBenchmarkError, load_recorded_benchmarks

COMMIT = "a" * 40
FREEZE = "c" * 64
FRAME_COLUMNS = ["fold_id", "h", "origin", "target_value", "forecast"]
RECORDED_ROOT = Path(__file__).resolve().parents[2] / "verification" / "6a-arm1-oos" / "root"
RECORDED_FREEZE = "04d35221aac91f2c7295c53b78af24917a3580a56dcbfdb2f43450931f2864fe"
MODELS = ("atkeson_ohanian", "bridge_regression", "matched_rw", "sarima_univariate", "seasonal_naive",
          "xgboost_full_pool")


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
        self.write_both()
        recorded = self.load()
        frames = {m: recorded.frame(m) for m in ("matched_rw", "atkeson_ohanian")}
        direct = {m: pd.DataFrame({c: f[c].to_numpy() for c in FRAME_COLUMNS}) for m, f in frames.items()}
        denominators = pd.DataFrame({"fold_id": [0, 1], "horizon_m": [6, 6], "mase_denominator": [0.8, 0.8]})
        kwargs = {"mase_denominators": denominators, "ao_model_id": "atkeson_ohanian"}
        table, common, missing = comparison_table(frames, **kwargs)
        table_direct, common_direct, missing_direct = comparison_table(direct, **kwargs)
        pd.testing.assert_frame_equal(table, table_direct)
        self.assertEqual((common, missing), (common_direct, missing_direct))
        pd.testing.assert_frame_equal(headline_table(frames, required=common, **kwargs),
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


class RealRecordedRootTests(unittest.TestCase):
    def test_real_arm1_panels_load_and_verify(self):
        recorded = load_recorded_benchmarks(RECORDED_ROOT, freeze_digest=RECORDED_FREEZE)
        self.assertEqual(recorded.digests["test"]["freeze_digest"], RECORDED_FREEZE)
        test_rows = 0
        for model in MODELS:
            frame = recorded.frame(model)
            self.assertEqual(list(frame.columns), FRAME_COLUMNS)
            test_rows += int((frame["origin"] >= "2010-01-01").sum())
        self.assertEqual(test_rows, 4608)
        self.assertEqual(len(recorded.scored("sarima_univariate")), len(recorded.frame("sarima_univariate")))

    def test_real_root_refuses_another_freeze(self):
        with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
            load_recorded_benchmarks(RECORDED_ROOT, freeze_digest="0" * 64)


if __name__ == "__main__":
    unittest.main()
