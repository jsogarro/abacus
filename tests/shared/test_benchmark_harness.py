"""Task 6a.2.4: tests for the cross-benchmark harness (src/abacus_core/benchmarks/harness.py)."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core.benchmarks.harness import (
    BENCHMARK_FRAME_COLUMNS, comparison_table, common_scoreable, coverage_table, describe_missing,
    headline_table,
    split_validation_test, summarize, validate_benchmark_frame,
)
from abacus_core.experiment_contracts import ContractViolation


class CoverageTableTests(unittest.TestCase):
    """D-092 parity: no model drops a fold because another could not forecast there.

    The headline metric is per model over its own origins, so the table that says *where*
    each model scored is what tells a reader when two numbers are not like for like.
    """

    def setUp(self) -> None:
        self.full = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 1, "h": 1, "origin": "2000-02-29", "target_value": 1.0, "forecast": 1.0},
        ])
        self.short = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
        ])

    def test_a_model_that_missed_a_fold_is_reported_rather_than_removed(self):
        table = coverage_table(
            {"full": self.full, "short": self.short}, required=_keys(self.full),
        ).set_index("model_id")
        self.assertEqual(int(table.loc["full", "n_required"]), 2)
        self.assertEqual(int(table.loc["full", "n_scored"]), 2)
        self.assertEqual(int(table.loc["full", "n_missing"]), 0)
        self.assertEqual(table.loc["full", "missing_folds"], "")
        # The short model is present, with its shortfall named, not dropped from the table.
        self.assertEqual(int(table.loc["short", "n_scored"]), 1)
        self.assertEqual(int(table.loc["short", "n_missing"]), 1)
        self.assertEqual(table.loc["short", "missing_folds"], "1")

    def test_the_common_set_still_shrinks_for_the_like_for_like_calculation(self):
        """Coverage is reported; the paired comparison still needs identical origins."""
        common, missing = common_scoreable({"full": self.full, "short": self.short})
        self.assertEqual(len(common), 1)
        self.assertEqual(len(missing["short"]), 1)

    def test_a_registered_row_no_frame_carries_is_missing_for_every_model(self):
        """The full-grid contract is enforced, not assumed: `required` is the registered set."""
        absent = (2, 1, pd.Timestamp("2000-03-31"))
        table = coverage_table(
            {"full": self.full, "short": self.short}, required=_keys(self.full) | {absent},
        ).set_index("model_id")
        for model_id in ("full", "short"):
            self.assertEqual(int(table.loc[model_id, "n_required"]), 3)
        self.assertEqual(int(table.loc["full", "n_missing"]), 1)
        self.assertEqual(table.loc["full", "missing_folds"], "2")
        self.assertEqual(table.loc["short", "missing_folds"], "1;2")

    def test_a_row_outside_required_is_not_counted_missing_for_anyone(self):
        """An unrealised-label origin carried (unscored) by every frame is not required."""
        unrealised = {"fold_id": 2, "h": 1, "origin": "2000-03-31", "target_value": np.nan, "forecast": 1.0}
        frames = {
            "full": _frame(self.full.to_dict("records") + [unrealised]),
            "short": _frame(self.short.to_dict("records") + [unrealised]),
        }
        table = coverage_table(frames, required=_keys(self.full)).set_index("model_id")
        self.assertEqual(int(table.loc["full", "n_required"]), 2)
        self.assertEqual(int(table.loc["full", "n_missing"]), 0)
        self.assertEqual(int(table.loc["short", "n_missing"]), 1)

    def test_a_scored_row_outside_required_is_refused(self):
        with self.assertRaisesRegex(ValueError, "outside required"):
            coverage_table({"full": self.full}, required=_keys(self.short))

    def test_required_has_no_default(self):
        with self.assertRaises(TypeError):
            coverage_table({"full": self.full})  # type: ignore[call-arg]


def _keys(frame):
    return {(int(r.fold_id), int(r.h), r.origin) for r in frame.itertuples()}


def _frame(rows):
    frame = pd.DataFrame(rows, columns=list(BENCHMARK_FRAME_COLUMNS))
    frame["fold_id"] = frame["fold_id"].astype(int)
    frame["h"] = frame["h"].astype(int)
    frame["origin"] = pd.to_datetime(frame["origin"])
    return frame


class ValidateBenchmarkFrameTests(unittest.TestCase):
    def test_missing_column_raises(self):
        frame = _frame([{"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0}])
        frame = frame.drop(columns=["forecast"])
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_benchmark_frame(frame, model_id="m")

    def test_non_integer_fold_id_raises(self):
        frame = _frame([{"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0}])
        frame["fold_id"] = frame["fold_id"].astype(float)
        with self.assertRaisesRegex(ValueError, "fold_id must be integer"):
            validate_benchmark_frame(frame, model_id="m")

    def test_non_datetime_origin_raises(self):
        frame = _frame([{"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0}])
        frame["origin"] = frame["origin"].astype(str)
        with self.assertRaisesRegex(ValueError, "origin must be a datetime"):
            validate_benchmark_frame(frame, model_id="m")

    def test_duplicate_rows_raise(self):
        frame = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 2.0, "forecast": 2.0},
        ])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_benchmark_frame(frame, model_id="m")


class SummarizeTests(unittest.TestCase):
    def test_counts_only_finite_forecast_and_target(self):
        frame = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 2.0},
            {"fold_id": 0, "h": 1, "origin": "2000-02-29", "target_value": np.nan, "forecast": 2.0},
            {"fold_id": 0, "h": 1, "origin": "2000-03-31", "target_value": 1.0, "forecast": np.nan},
        ])
        summary = summarize(frame, model_id="m")
        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["fold_id"], 0)
        self.assertEqual(row["h"], 1)
        self.assertEqual(row["n_scored"], 1)
        self.assertAlmostEqual(row["mae"], 1.0)
        self.assertAlmostEqual(row["rmse"], 1.0)

    def test_zero_scored_fold_is_a_row_not_absent(self):
        frame = _frame([{"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": np.nan, "forecast": 1.0}])
        summary = summarize(frame, model_id="m")
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary.iloc[0]["n_scored"], 0)
        self.assertTrue(np.isnan(summary.iloc[0]["mae"]))

    def test_known_answer_mae_and_rmse(self):
        frame = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 5.0},
            {"fold_id": 0, "h": 6, "origin": "2000-02-29", "target_value": 2.0, "forecast": 1.0},
        ])
        summary = summarize(frame, model_id="m")
        # errors are +3 and -1: mae = 2.0, rmse = sqrt((9+1)/2) = sqrt(5)
        self.assertAlmostEqual(summary.iloc[0]["mae"], 2.0)
        self.assertAlmostEqual(summary.iloc[0]["rmse"], float(np.sqrt(5.0)))


class CommonScoreableTests(unittest.TestCase):
    def test_union_intersection_and_missing(self):
        a = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": np.nan, "forecast": 1.0},
        ])
        b = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 1.0, "forecast": 1.0},
        ])
        common, missing = common_scoreable({"a": a, "b": b})
        self.assertEqual(common, {(0, 6, pd.Timestamp("2000-01-31"))})
        self.assertEqual(missing["a"], {(1, 6, pd.Timestamp("2000-02-29"))})
        self.assertEqual(missing["b"], set())

    def test_partial_origin_gap_within_a_shared_fold_is_reported(self):
        # Reviewer's reported case (PR #217 review): a model can score part of a fold without
        # scoring all of it, so a shared (fold_id, h) is not enough to call every origin shared.
        origins = ["2000-01-31", "2000-02-29", "2000-03-31"]
        complete = _frame([{"fold_id": 0, "h": 1, "origin": o, "target_value": 0.0, "forecast": 1.0}
                            for o in origins])
        gapped = _frame([{"fold_id": 0, "h": 1, "origin": o, "target_value": 0.0, "forecast": v}
                          for o, v in zip(origins, [1.0, 1.0, np.nan])])
        common, missing = common_scoreable({"complete": complete, "gapped": gapped})
        self.assertEqual(common, {(0, 1, pd.Timestamp(origins[0])), (0, 1, pd.Timestamp(origins[1]))})
        self.assertEqual(missing["gapped"], {(0, 1, pd.Timestamp(origins[2]))})
        self.assertEqual(missing["complete"], set())

    def test_empty_frames_mapping_raises(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            common_scoreable({})

    def test_a_row_nobody_scores_appears_in_every_models_missing(self):
        # Both models' frames carry a row for 2000-03-31, but neither scores it (NaN in both).
        # It must not silently vanish from both `common` and `missing`: every model is missing it.
        a = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 0, "h": 1, "origin": "2000-03-31", "target_value": np.nan, "forecast": 1.0},
        ])
        b = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 0, "h": 1, "origin": "2000-03-31", "target_value": 1.0, "forecast": np.nan},
        ])
        common, missing = common_scoreable({"a": a, "b": b})
        unscored_row = (0, 1, pd.Timestamp("2000-03-31"))
        self.assertEqual(common, {(0, 1, pd.Timestamp("2000-01-31"))})
        self.assertIn(unscored_row, missing["a"])
        self.assertIn(unscored_row, missing["b"])

    def test_asked_universe_is_recoverable_from_common_and_missing(self):
        a = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 0, "h": 1, "origin": "2000-02-29", "target_value": np.nan, "forecast": 1.0},
        ])
        b = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 0, "h": 1, "origin": "2000-02-29", "target_value": 1.0, "forecast": 1.0},
        ])
        common, missing = common_scoreable({"a": a, "b": b})
        asked = common | set().union(*missing.values())
        self.assertEqual(asked, {(0, 1, pd.Timestamp("2000-01-31")), (0, 1, pd.Timestamp("2000-02-29"))})

    def test_describe_missing_is_sorted(self):
        lines = describe_missing({
            "b": {(2, 6, pd.Timestamp("2000-06-30"))},
            "a": {(0, 1, pd.Timestamp("2000-01-31")), (1, 1, pd.Timestamp("2000-02-29"))},
        })
        self.assertEqual(lines, [
            "fold 0 h 1 origin 2000-01-31: no a score",
            "fold 1 h 1 origin 2000-02-29: no a score",
            "fold 2 h 6 origin 2000-06-30: no b score",
        ])


class ComparisonTableTests(unittest.TestCase):
    def setUp(self):
        # Two folds, one horizon (h=6). AO is the reference model. "m" tracks AO exactly on
        # fold 0 and is off by a constant 1.0 on fold 1 so ratio_vs_ao and MASE differ by fold.
        self.ao = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 2.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 3.0, "forecast": 3.0},
        ])
        self.m = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 2.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 3.0, "forecast": 4.0},
        ])
        self.mase_denominators = pd.DataFrame({
            "fold_id": [0, 1], "horizon_m": [6, 6], "mase_denominator": [2.0, 1.0],
        })

    def test_ao_model_id_must_be_present(self):
        with self.assertRaisesRegex(ValueError, "ao_model_id"):
            comparison_table({"m": self.m}, mase_denominators=self.mase_denominators, ao_model_id="missing")

    def test_disagreeing_target_values_at_the_same_row_raise(self):
        # A-13: every benchmark forecasts the identical target object, so two models reporting
        # a different target_value for the same (fold_id, h, origin) signals a reader bug.
        mismatched = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 99.0, "forecast": 2.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 3.0, "forecast": 4.0},
        ])
        with self.assertRaisesRegex(ValueError, "target_value disagrees"):
            comparison_table(
                {"ao": self.ao, "m": mismatched}, mase_denominators=self.mase_denominators, ao_model_id="ao",
            )

    def test_mae_rmse_mase_and_ratio(self):
        table, common, missing = comparison_table(
            {"ao": self.ao, "m": self.m}, mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        self.assertEqual(common, {(0, 6, pd.Timestamp("2000-01-31")), (1, 6, pd.Timestamp("2000-02-29"))})
        self.assertEqual(missing, {"ao": set(), "m": set()})

        ao_row = table.loc[table["model_id"] == "ao"].iloc[0]
        self.assertAlmostEqual(ao_row["mae"], 0.0)

        m_row = table.loc[table["model_id"] == "m"].iloc[0]
        # m's errors: fold 0 -> 0.0, fold 1 -> 1.0; mae = 0.5
        self.assertAlmostEqual(m_row["mae"], 0.5)
        self.assertAlmostEqual(m_row["rmse"], float(np.sqrt(0.5)))
        # per-fold MASE: fold 0 -> 0/2 = 0, fold 1 -> 1/1 = 1; mean 0.5, median 0.5
        self.assertAlmostEqual(m_row["mase_mean"], 0.5)
        self.assertAlmostEqual(m_row["mase_median"], 0.5)
        # ao's own mae is 0 at this horizon, so the ratio is only meaningful for ao != 0;
        # re-derive with a nonzero ao to check the division itself below.
        self.assertEqual(int(m_row["n_scored"]), 2)
        self.assertAlmostEqual(m_row["n_eff"], 2 / 6)

    def test_mase_median_differs_from_mean_over_three_folds(self):
        # Per-fold MASE 0, 0, 3: mean 1, median 0. Two folds cannot tell the two apart.
        rows = [
            {"fold_id": i, "h": 6, "origin": f"2000-0{i + 1}-28", "target_value": 2.0, "forecast": 2.0 + err}
            for i, err in enumerate([0.0, 0.0, 3.0])
        ]
        m = _frame(rows)
        denominators = pd.DataFrame({"fold_id": [0, 1, 2], "horizon_m": [6, 6, 6], "mase_denominator": [1.0] * 3})
        table, _, _ = comparison_table({"m": m}, mase_denominators=denominators, ao_model_id="m")
        row = table.iloc[0]
        self.assertAlmostEqual(row["mase_mean"], 1.0)
        self.assertAlmostEqual(row["mase_median"], 0.0)

    def test_scored_fold_without_a_usable_mase_denominator_raises(self):
        # Fold 1 is scored but has no denominator row (NaN), or a non-positive / non-finite one.
        for bad in (None, np.nan, 0.0, -1.0, np.inf):
            with self.subTest(denominator=bad):
                denominators = pd.DataFrame({"fold_id": [0], "horizon_m": [6], "mase_denominator": [2.0]})
                if bad is not None:
                    denominators = pd.DataFrame(
                        {"fold_id": [0, 1], "horizon_m": [6, 6], "mase_denominator": [2.0, bad]},
                    )
                with self.assertRaisesRegex(ContractViolation, "MASE denominator"):
                    comparison_table(
                        {"ao": self.ao, "m": self.m}, mase_denominators=denominators, ao_model_id="ao",
                    )

    def test_ratio_vs_ao_with_nonzero_ao_error(self):
        ao = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 3.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 3.0, "forecast": 5.0},
        ])
        m = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 4.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 3.0, "forecast": 7.0},
        ])
        table, _, _ = comparison_table(
            {"ao": ao, "m": m}, mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        # ao's mae at h=6 is mean(1, 2) = 1.5; m's mae is mean(2, 4) = 3.0; ratio = 2.0
        m_row = table.loc[table["model_id"] == "m"].iloc[0]
        self.assertAlmostEqual(m_row["ratio_vs_ao"], 2.0)

    def test_missing_fold_excludes_it_from_every_model(self):
        # "m" has no row for fold 1, so the common set should drop to fold 0 only, and
        # "ao"'s own aggregate must also be restricted to fold 0 (not silently kept at 2 folds).
        m = _frame([{"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 2.0}])
        table, common, missing = comparison_table(
            {"ao": self.ao, "m": m}, mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        self.assertEqual(common, {(0, 6, pd.Timestamp("2000-01-31"))})
        self.assertEqual(missing["m"], {(1, 6, pd.Timestamp("2000-02-29"))})
        ao_row = table.loc[table["model_id"] == "ao"].iloc[0]
        self.assertEqual(int(ao_row["n_scored"]), 1)

    def test_ratio_vs_ao_is_pairwise_not_narrowed_by_a_third_models_coverage(self):
        """HTM3 review of PR #221 (blocking item 2): a third model's own poor
        coverage must not degrade an unrelated pair's ratio. "weak" only
        reaches fold 0, so the panel-wide common set (used by mae/rmse/mase)
        narrows to fold 0 alone; "strong"'s own ratio against "ao" must still
        use both folds, since "strong" and "ao" share both.
        """
        ao = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 0.0, "forecast": 1.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 0.0, "forecast": 4.0},
        ])
        strong = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 0.0, "forecast": 3.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 0.0, "forecast": 4.0},
        ])
        weak = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 0.0, "forecast": 1.0},
        ])
        table, common, missing = comparison_table(
            {"ao": ao, "strong": strong, "weak": weak},
            mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        # The panel-wide common set is narrowed to fold 0 by "weak" (used for mae/rmse/mase).
        self.assertEqual(common, {(0, 6, pd.Timestamp("2000-01-31"))})
        strong_row = table.loc[table["model_id"] == "strong"].iloc[0]
        # Pairwise (both folds): strong mae = mean(3, 4) = 3.5; ao mae = mean(1, 4) = 2.5; ratio = 1.4.
        # The old global-common reading (fold 0 only) would give 3.0 / 1.0 = 3.0 instead.
        self.assertAlmostEqual(strong_row["ratio_vs_ao"], 3.5 / 2.5)
        self.assertEqual(int(strong_row["n_paired"]), 2)
        self.assertEqual(int(strong_row["n_scored"]), 1)  # panel-wide common set, unchanged meaning

    def test_a_model_missing_a_fold_still_has_headline_metrics_on_its_own_rows(self):
        ao = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 2.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 3.0, "forecast": 5.0},
        ])
        m = _frame([{"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 2.0, "forecast": 4.0}])
        frames = {"ao": ao, "m": m}
        headline = headline_table(
            frames, mase_denominators=self.mase_denominators, ao_model_id="ao", required=_keys(ao),
        )
        adjusted, _, _ = comparison_table(
            frames, mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        own = headline.loc[headline["model_id"] == "m"].iloc[0]
        self.assertAlmostEqual(own["mae"], 2.0)
        self.assertEqual(int(own["n_scored"]), 1)
        self.assertEqual(int(own["n_missing"]), 1)
        self.assertEqual(own["missing_folds"], "1")
        ao_headline = headline.loc[headline["model_id"] == "ao"].iloc[0]
        ao_adjusted = adjusted.loc[adjusted["model_id"] == "ao"].iloc[0]
        self.assertEqual(int(ao_headline["n_scored"]), 2)
        self.assertEqual(int(ao_adjusted["n_scored"]), 1)
        self.assertAlmostEqual(ao_headline["mae"], 1.0)
        self.assertAlmostEqual(ao_adjusted["mae"], 0.0)
        self.assertFalse(any("paired" in column or "hac" in column for column in headline.columns))
        self.assertNotIn("n_missing", adjusted.columns)
        self.assertNotIn("missing_folds", adjusted.columns)

    def test_headline_ratio_vs_ao_is_the_pairwise_ratio(self):
        # "m" scored fold 1, which AO missed, so the pair shares fold 0 alone: 6.0 / 2.0.
        # Dividing m's own-origin MAE, mean(6, 18), by AO's shared-origin MAE gave 6.0.
        ao = _frame([{"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 0.0, "forecast": 2.0}])
        m = _frame([
            {"fold_id": 0, "h": 6, "origin": "2000-01-31", "target_value": 0.0, "forecast": 6.0},
            {"fold_id": 1, "h": 6, "origin": "2000-02-29", "target_value": 0.0, "forecast": 18.0},
        ])
        frames = {"ao": ao, "m": m}
        headline = headline_table(
            frames, mase_denominators=self.mase_denominators, ao_model_id="ao", required=_keys(m),
        )
        adjusted, _, _ = comparison_table(frames, mase_denominators=self.mase_denominators, ao_model_id="ao")
        own = headline.loc[headline["model_id"] == "m"].iloc[0]
        self.assertAlmostEqual(own["ratio_vs_ao"], 3.0)
        self.assertAlmostEqual(own["mae"], 12.0)   # the model's own MAE still spans both folds
        self.assertAlmostEqual(adjusted.loc[adjusted["model_id"] == "m"].iloc[0]["ratio_vs_ao"], 3.0)

    def test_partial_fold_gap_restricts_every_model_to_shared_origins(self):
        # Reviewer's reported case (PR #217 review): a three-origin fold where one model has
        # errors [1, 1, NaN] and the others have [1, 1, 100]. Before the fix, a shared
        # (fold_id, h) let every model's aggregate run over its own full row count, reporting
        # MAE 1 vs 34 with no missing-fold diagnostic and n_scored/n_eff counting all three rows.
        # After the fix, every model's aggregate is restricted to the two origins all three
        # share, and the third origin shows up in `missing` for the gapped model only.
        origins = ["2000-01-31", "2000-02-29", "2000-03-31"]
        ao = _frame([{"fold_id": 0, "h": 1, "origin": o, "target_value": 0.0, "forecast": e}
                     for o, e in zip(origins, [1.0, 1.0, 100.0])])
        complete = _frame([{"fold_id": 0, "h": 1, "origin": o, "target_value": 0.0, "forecast": e}
                            for o, e in zip(origins, [1.0, 1.0, 100.0])])
        gapped = _frame([{"fold_id": 0, "h": 1, "origin": o, "target_value": 0.0, "forecast": e}
                          for o, e in zip(origins, [1.0, 1.0, np.nan])])
        mase_denominators = pd.DataFrame({"fold_id": [0], "horizon_m": [1], "mase_denominator": [1.0]})
        table, common, missing = comparison_table(
            {"ao": ao, "complete": complete, "gapped": gapped},
            mase_denominators=mase_denominators, ao_model_id="ao",
        )
        self.assertEqual(common, {(0, 1, pd.Timestamp(origins[0])), (0, 1, pd.Timestamp(origins[1]))})
        self.assertEqual(missing["gapped"], {(0, 1, pd.Timestamp(origins[2]))})
        self.assertEqual(missing["ao"], set())
        self.assertEqual(missing["complete"], set())
        for model_id in ("ao", "complete", "gapped"):
            row = table.loc[table["model_id"] == model_id].iloc[0]
            self.assertAlmostEqual(row["mae"], 1.0, msg=model_id)
            self.assertEqual(int(row["n_scored"]), 2, msg=model_id)
            self.assertAlmostEqual(row["n_eff"], 2.0, msg=model_id)

    def test_no_common_combinations_returns_empty_table(self):
        m = _frame([{"fold_id": 9, "h": 6, "origin": "2005-01-31", "target_value": 1.0, "forecast": 1.0}])
        table, common, missing = comparison_table(
            {"ao": self.ao, "m": m}, mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        self.assertEqual(len(table), 0)
        self.assertEqual(common, set())

    def test_directional_accuracy_known_answer(self):
        # h = 1: at origin t, the prior same-horizon actual is read at t - 1 month.
        prior_actuals = {1: pd.Series(
            {pd.Timestamp("1999-12-31"): 1.0, pd.Timestamp("2000-01-31"): 2.0},
        )}
        ao = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 3.0, "forecast": 3.0},
            {"fold_id": 0, "h": 1, "origin": "2000-02-29", "target_value": 1.0, "forecast": 1.0},
        ])
        # Row 1: prior=1.0, actual=3.0 (accelerating, +); forecast=4.0 also accelerating (+) -> hit.
        # Row 2: prior=2.0, actual=1.0 (decelerating, -); forecast=4.0 would be accelerating (+) -> miss.
        m = _frame([
            {"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 3.0, "forecast": 4.0},
            {"fold_id": 0, "h": 1, "origin": "2000-02-29", "target_value": 1.0, "forecast": 4.0},
        ])
        mase_denominators = pd.DataFrame({"fold_id": [0], "horizon_m": [1], "mase_denominator": [1.0]})
        table, _, _ = comparison_table(
            {"ao": ao, "m": m}, mase_denominators=mase_denominators, ao_model_id="ao",
            prior_actuals=prior_actuals,
        )
        m_row = table.loc[table["model_id"] == "m"].iloc[0]
        self.assertAlmostEqual(m_row["directional_accuracy"], 0.5)

    def test_tied_actual_acceleration_is_excluded_not_a_miss(self):
        prior_actuals = {1: pd.Series({pd.Timestamp("1999-12-31"): 2.0})}
        ao = _frame([{"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 2.0, "forecast": 2.0}])
        m = _frame([{"fold_id": 0, "h": 1, "origin": "2000-01-31", "target_value": 2.0, "forecast": 5.0}])
        mase_denominators = pd.DataFrame({"fold_id": [0], "horizon_m": [1], "mase_denominator": [1.0]})
        table, _, _ = comparison_table(
            {"ao": ao, "m": m}, mase_denominators=mase_denominators, ao_model_id="ao",
            prior_actuals=prior_actuals,
        )
        m_row = table.loc[table["model_id"] == "m"].iloc[0]
        self.assertTrue(np.isnan(m_row["directional_accuracy"]))

    def test_directional_accuracy_is_nan_without_prior_actuals(self):
        table, _, _ = comparison_table(
            {"ao": self.ao, "m": self.m}, mase_denominators=self.mase_denominators, ao_model_id="ao",
        )
        self.assertTrue(table["directional_accuracy"].isna().all())


class SplitValidationTestTests(unittest.TestCase):
    def test_test_rows_are_everything_after_the_boundary(self):
        frame = _frame([
            {"fold_id": 0, "h": 1, "origin": "2009-11-30", "target_value": 1.0, "forecast": 1.0},
            {"fold_id": 40, "h": 1, "origin": "2010-01-31", "target_value": 1.0, "forecast": 1.0},
        ])
        validation, test = split_validation_test(
            frame, validation_scoreable_origins={1: {pd.Timestamp("2009-11-30")}},
        )
        self.assertEqual(len(validation), 1)
        self.assertEqual(len(test), 1)
        self.assertEqual(validation.iloc[0]["origin"], pd.Timestamp("2009-11-30"))
        self.assertEqual(test.iloc[0]["origin"], pd.Timestamp("2010-01-31"))

    def test_validation_rows_outside_the_trimmed_set_are_dropped_from_both(self):
        # An origin before the boundary but not PR-3.14-scoreable (its label would realise
        # in the test period) must not appear in either half.
        frame = _frame([{"fold_id": 39, "h": 12, "origin": "2009-12-31", "target_value": 1.0, "forecast": 1.0}])
        validation, test = split_validation_test(frame, validation_scoreable_origins={12: set()})
        self.assertEqual(len(validation), 0)
        self.assertEqual(len(test), 0)

    def test_validation_scoreable_origin_is_kept(self):
        frame = _frame([{"fold_id": 0, "h": 6, "origin": "2000-06-30", "target_value": 1.0, "forecast": 1.0}])
        validation, test = split_validation_test(
            frame, validation_scoreable_origins={6: {pd.Timestamp("2000-06-30")}},
        )
        self.assertEqual(len(validation), 1)
        self.assertEqual(len(test), 0)

    def test_scoreable_origins_keyed_by_a_different_horizon_do_not_leak(self):
        frame = _frame([{"fold_id": 0, "h": 6, "origin": "2000-06-30", "target_value": 1.0, "forecast": 1.0}])
        validation, test = split_validation_test(
            frame, validation_scoreable_origins={1: {pd.Timestamp("2000-06-30")}},
        )
        self.assertEqual(len(validation), 0)
        self.assertEqual(len(test), 0)


if __name__ == "__main__":
    unittest.main()
