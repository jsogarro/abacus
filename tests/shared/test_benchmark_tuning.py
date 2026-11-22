"""Tests for src/abacus_core/benchmarks/tuning.py: registries, the validation selector, freeze/guard."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core import timing
from abacus_core.benchmarks.harness import BENCHMARK_FRAME_COLUMNS
from abacus_core.benchmarks.tuning import (
    BRIDGE_CANDIDATES, SARIMA_ORDER_RULES, XGBOOST_CANDIDATES,
    fallback_ids_at_horizon, freeze_selection, sarima_fallback_frame, select_candidate,
    test_required_mask, validation_required_mask, verify_freeze,
)
from abacus_core.tuning.benchmarks import SARIMA_ORDER_RULES as REGISTERED_SARIMA_RULES
from abacus_core.tuning.registry import BRIDGE_PROFILES, XGBOOST_PROFILES


def _quarterly_folds(horizon: int, periods: int = 96) -> tuple[timing.FoldWindow, ...]:
    declared = timing.TimingPolicy(
        mode="rolling", rolling_window_years=5, validation_months=0,
        test_months=3, embargo_months=max(3, horizon - 1),
        purge_months=horizon, stage_id="3.1.2", rolling_status="verified",
    )
    index = pd.date_range("1990-01-31", periods=periods, freq="ME")
    return timing.build_monthly_folds(index, declared, n_folds=None, min_train_months=1)


def _frame(rows):
    frame = pd.DataFrame(rows, columns=list(BENCHMARK_FRAME_COLUMNS))
    frame["fold_id"] = frame["fold_id"].astype(int)
    frame["h"] = frame["h"].astype(int)
    frame["origin"] = pd.to_datetime(frame["origin"])
    return frame


class RegistryTests(unittest.TestCase):
    def test_bridge_registry_has_six_distinct_candidates(self):
        self.assertEqual([c.candidate_id for c in BRIDGE_CANDIDATES],
                         ["B1", "B2", "B3", "B4", "B5", "B6"])
        self.assertEqual(len({(c.ar_lags, c.market_lag_count) for c in BRIDGE_CANDIDATES}), 6)

    def test_xgboost_registry_has_thirteen_distinct_candidates(self):
        self.assertEqual(len(XGBOOST_CANDIDATES), 13)
        self.assertEqual(len({c.candidate_id for c in XGBOOST_CANDIDATES}), 13)
        # X13 is the stated library default, kept for coverage.
        x13 = next(c for c in XGBOOST_CANDIDATES if c.candidate_id == "X13")
        self.assertEqual((x13.learning_rate, x13.n_estimators, x13.max_depth), (0.3, 500, 6))

    def test_sarima_registry_has_four_rules_s4_is_per_fold(self):
        self.assertEqual([c.candidate_id for c in SARIMA_ORDER_RULES], ["S1", "S2", "S3", "S4"])
        fixed = {c.candidate_id: c.order for c in SARIMA_ORDER_RULES if c.order is not None}
        self.assertEqual(fixed, {"S1": (0, 1, 1), "S2": (1, 1, 1), "S3": (2, 1, 0)})
        s4 = next(c for c in SARIMA_ORDER_RULES if c.candidate_id == "S4")
        self.assertIsNone(s4.order)
        # S4's seasonal order is itself searched (P, Q, D over {0,1}); there is no fixed value
        # to freeze, so it must be None rather than a value that was never actually fitted
        # (HTM3 review of PR #217, C1).
        self.assertIsNone(s4.seasonal_order)

    def test_bridge_and_xgboost_registries_match_the_pinned_tuning_registry(self):
        """C1 (HTM3 review of PR #217): this module's candidates must be the same values as
        tuning.registry's DU-007-pinned tables, not an independently maintained copy that can
        drift while the pinned digest stays unaware.
        """
        self.assertEqual(
            [(c.candidate_id, c.ar_lags, c.market_lag_count) for c in BRIDGE_CANDIDATES],
            [(row.candidate_id, row.cpi_ar_lags, row.market_lag_count) for row in BRIDGE_PROFILES],
        )
        self.assertEqual(
            [
                (c.candidate_id, c.learning_rate, c.n_estimators, c.max_depth, c.min_child_weight, c.lags_per_node)
                for c in XGBOOST_CANDIDATES
            ],
            [
                (row.candidate_id, row.learning_rate, row.trees, row.depth, row.min_child_weight, row.lags_per_node)
                for row in XGBOOST_PROFILES
            ],
        )

    def test_sarima_registry_matches_the_tuning_benchmarks_module(self):
        """C1/C2 (HTM3 review of PR #217): the 6a.2.4 notebook path and the 6a.EXE path
        (abacus_core.tuning.benchmarks) must name the same four SARIMA rules.
        """
        self.assertEqual(
            [(c.candidate_id, c.order, c.seasonal_order) for c in SARIMA_ORDER_RULES],
            [(rule.rule_id, rule.order, rule.seasonal_order) for rule in REGISTERED_SARIMA_RULES],
        )


class ValidationRequiredMaskTests(unittest.TestCase):
    def test_matches_trim_counts_and_pairs_each_origin_with_its_own_fold(self):
        horizon = 1
        folds = _quarterly_folds(horizon)
        trim = timing.scoreable_validation_origins(folds, horizon)
        required = validation_required_mask(folds, horizon, trim)

        self.assertEqual(len(required), len(trim.origins))
        self.assertEqual({origin for _, _, origin in required}, set(trim.origins))
        self.assertEqual({h for _, h, _ in required}, {horizon})
        fold_by_id = {fold.fold_id: fold for fold in folds}
        for fold_id, h, origin in required:
            self.assertIn(fold_id, trim.fold_ids)
            self.assertIn(origin, fold_by_id[fold_id].test_origins)
            self.assertEqual(h, horizon)

    def test_wrong_horizon_raises(self):
        folds = _quarterly_folds(1)
        trim = timing.scoreable_validation_origins(folds, 1)
        with self.assertRaisesRegex(ValueError, "horizon"):
            validation_required_mask(folds, 3, trim)


class TestPeriodRequiredMaskTests(unittest.TestCase):
    def setUp(self):
        self.h = 1
        self.folds = _quarterly_folds(self.h, periods=300)
        self.test_origins = {
            (fold.fold_id, self.h, fold.month_ends[position]): fold.month_ends[position]
            for fold in self.folds for position in fold.test_positions
            if fold.month_ends[position] > pd.Timestamp("2009-12-31")
        }
        self.assertGreater(len(self.test_origins), 3)
        origins = sorted(set(self.test_origins.values()))
        self.unrealised = origins[-2:]
        self.target = pd.DataFrame({
            "origin": origins,
            "target_value": [1.0] * (len(origins) - 2) + [np.nan, np.nan],
        })

    def test_every_realised_test_origin_is_required_with_its_own_fold(self):
        required = test_required_mask(self.folds, self.h, self.target)
        expected = {key for key, origin in self.test_origins.items() if origin not in self.unrealised}
        self.assertEqual(required, expected)

    def test_only_test_period_origins_appear(self):
        required = test_required_mask(self.folds, self.h, self.target)
        self.assertTrue(all(origin > pd.Timestamp("2009-12-31") for _, _, origin in required))

    def test_unrealised_labels_are_excluded_by_default_and_kept_when_the_switch_is_off(self):
        kept = test_required_mask(self.folds, self.h, self.target, exclude_unrealised=False)
        self.assertEqual(set(self.test_origins), kept)
        excluded = test_required_mask(self.folds, self.h, self.target)
        self.assertEqual({origin for _, _, origin in set(self.test_origins) - excluded}, set(self.unrealised))

    def test_an_origin_absent_from_the_target_frame_counts_as_unrealised(self):
        short = self.target.iloc[:-5]
        required = test_required_mask(self.folds, self.h, short)
        self.assertTrue(all(origin in set(short["origin"]) for _, _, origin in required))


class SarimaFallbackFrameTests(unittest.TestCase):
    """One row per (period, h, candidate, fold) that fell back, and nothing else."""

    def setUp(self):
        # Validation: S1 fell back at h=1 on folds 3 and 4 and at h=3 on fold 3; S2 at h=3 on fold 9;
        # S3 never fell back. Test: fold 7 at h=1 and fold 8 at h=3 fell back under the winner.
        self.validation = {
            "S1": {(3, 1): "m", (4, 1): "m", (3, 3): "m"},
            "S2": {(9, 3): "m"},
            "S3": {},
        }
        self.test = {1: {(7, 1): "m"}, 3: {(8, 3): "m"}}
        self.winners = {1: "S1", 3: "S2"}

    def _rows(self, **overrides):
        args = {"validation": self.validation, "test": self.test, "winners": self.winners}
        args.update(overrides)
        frame = sarima_fallback_frame(args["validation"], args["test"], args["winners"])
        self.assertEqual(list(frame.columns), ["period", "h", "candidate_id", "fold_id"])
        return sorted(map(tuple, frame.to_records(index=False).tolist()))

    def test_exactly_the_planted_rows_and_no_others(self):
        self.assertEqual(self._rows(), sorted([
            ("validation", 1, "S1", 3), ("validation", 1, "S1", 4), ("validation", 3, "S1", 3),
            ("validation", 3, "S2", 9),
            ("test", 1, "S1", 7), ("test", 3, "S2", 8),
        ]))

    def test_validation_rows_survive_without_test_fallbacks(self):
        self.assertEqual({row[0] for row in self._rows(test={})}, {"validation"})

    def test_test_rows_survive_without_validation_fallbacks(self):
        self.assertEqual({row[0] for row in self._rows(validation={})}, {"test"})

    def test_an_h1_fold_does_not_leak_into_h6(self):
        rows = self._rows(winners={1: "S1", 6: "S1"}, test={1: {(7, 1): "m"}, 6: {(7, 1): "m"}})
        self.assertEqual([row for row in rows if row[1] == 6], [])

    def test_a_test_row_carries_the_winner_not_a_losing_candidate(self):
        rows = self._rows()
        self.assertIn(("test", 3, "S2", 8), rows)
        self.assertNotIn(("test", 3, "S1", 8), rows)

    def test_no_fallbacks_gives_an_empty_frame_with_the_columns(self):
        frame = sarima_fallback_frame({"S1": {}}, {}, {1: "S1"})
        self.assertTrue(frame.empty)
        self.assertEqual(list(frame.columns), ["period", "h", "candidate_id", "fold_id"])


class SelectCandidateTests(unittest.TestCase):
    def setUp(self):
        self.required = {
            (0, 6, pd.Timestamp("2000-01-31")),
            (0, 6, pd.Timestamp("2000-02-29")),
            (1, 6, pd.Timestamp("2000-04-30")),
        }

    def _complete_frame(self, errors):
        rows = [
            {"fold_id": fold_id, "h": 6, "origin": origin, "target_value": 0.0, "forecast": error}
            for (fold_id, _, origin), error in zip(sorted(self.required), errors)
        ]
        return _frame(rows)

    def test_minimum_pooled_mse_wins(self):
        evaluations = {
            "A": self._complete_frame([1.0, 1.0, 1.0]),   # MSE 1.0
            "B": self._complete_frame([2.0, 2.0, 2.0]),   # MSE 4.0
        }
        result = select_candidate("bridge", 6, self.required, evaluations)
        self.assertEqual(result.selected_candidate_id, "A")
        self.assertAlmostEqual(result.pooled_mse, 1.0)
        self.assertTrue(all(row.eligible for row in result.trace))

    def test_incomplete_candidate_is_ineligible_and_cannot_win(self):
        # "A" is missing one required row even though its MSE on what it did score is lower.
        incomplete = self._complete_frame([0.0, 0.0, 0.0])
        incomplete.loc[incomplete.index[-1], "forecast"] = np.nan
        evaluations = {
            "A": incomplete,
            "B": self._complete_frame([5.0, 5.0, 5.0]),
        }
        result = select_candidate("bridge", 6, self.required, evaluations)
        self.assertEqual(result.selected_candidate_id, "B")
        trace_by_id = {row.candidate_id: row for row in result.trace}
        self.assertFalse(trace_by_id["A"].eligible)
        self.assertEqual(trace_by_id["A"].n_scored, 2)
        self.assertEqual(trace_by_id["A"].n_required, 3)
        self.assertTrue(trace_by_id["B"].eligible)

    def test_no_eligible_candidate_raises(self):
        incomplete_a = self._complete_frame([0.0, 0.0, np.nan])
        incomplete_b = self._complete_frame([0.0, np.nan, 0.0])
        with self.assertRaisesRegex(ValueError, "no candidate scored every required"):
            select_candidate("bridge", 6, self.required, {"A": incomplete_a, "B": incomplete_b})

    def test_exact_tie_breaks_on_lowest_candidate_id(self):
        evaluations = {
            "B": self._complete_frame([1.0, 1.0, 1.0]),
            "A": self._complete_frame([1.0, 1.0, 1.0]),
        }
        result = select_candidate("bridge", 6, self.required, evaluations)
        self.assertEqual(result.selected_candidate_id, "A")

    def test_the_tie_break_is_string_order_not_natural_order(self):
        """`S10` sorts before `S2` as text; a natural-order mutant would pick `S2`."""
        evaluations = {
            "S2": self._complete_frame([1.0, 1.0, 1.0]),
            "S10": self._complete_frame([1.0, 1.0, 1.0]),
        }
        result = select_candidate("sarima", 6, self.required, evaluations)
        self.assertEqual(result.selected_candidate_id, "S10")

    def test_the_fallback_folds_are_recorded_against_their_candidate(self):
        evaluations = {
            "S1": self._complete_frame([1.0, 1.0, 1.0]),
            "S2": self._complete_frame([2.0, 2.0, 2.0]),
        }
        result = select_candidate(
            "sarima", 6, self.required, evaluations, fallbacks={"S2": (3, 7)}
        )
        recorded = {row.candidate_id: row for row in result.trace}
        self.assertEqual(recorded["S1"].fallback_folds, ())
        self.assertEqual(recorded["S1"].n_fallback, 0)
        self.assertEqual(recorded["S2"].fallback_folds, (3, 7))
        self.assertEqual(recorded["S2"].n_fallback, 2)
        # The label is evidence, never a scoring input: S2 still loses on MSE.
        self.assertEqual(result.selected_candidate_id, "S1")

    def test_each_horizon_is_handed_only_its_own_fallback_folds(self):
        # S2 fell back on two folds at h=1 and one at h=6. Each selection sees only its own.
        recorded = {"S2": {(1, 1): True, (4, 1): True, (2, 6): True}}
        evaluations = {"S2": self._complete_frame([1.0, 1.0, 1.0])}
        at_h1 = fallback_ids_at_horizon(recorded, 1)
        at_h6 = fallback_ids_at_horizon(recorded, 6)
        self.assertEqual(at_h1, {"S2": (1, 4)})
        self.assertEqual(at_h6, {"S2": (2,)})
        h1 = select_candidate("sarima", 1, self.required, evaluations, fallbacks=at_h1)
        h6 = select_candidate("sarima", 6, self.required, evaluations, fallbacks=at_h6)
        self.assertEqual(h1.trace[0].fallback_folds, (1, 4))
        self.assertEqual(h1.trace[0].n_fallback, 2)
        self.assertEqual(h6.trace[0].fallback_folds, (2,))
        self.assertEqual(h6.trace[0].n_fallback, 1)

    def test_fallback_folds_for_an_unevaluated_candidate_are_refused(self):
        evaluations = {"S1": self._complete_frame([1.0, 1.0, 1.0])}
        with self.assertRaisesRegex(ValueError, "were not evaluated"):
            select_candidate("sarima", 6, self.required, evaluations, fallbacks={"S9": (1,)})

    def test_a_repeated_fallback_fold_is_refused(self):
        evaluations = {"S1": self._complete_frame([1.0, 1.0, 1.0])}
        with self.assertRaisesRegex(ValueError, "repeat a fold id"):
            select_candidate("sarima", 6, self.required, evaluations, fallbacks={"S1": (2, 2)})

    def test_empty_required_raises(self):
        with self.assertRaisesRegex(ValueError, "required validation mask is empty"):
            select_candidate("bridge", 6, set(), {"A": self._complete_frame([1.0, 1.0, 1.0])})

    def test_no_candidates_raises(self):
        with self.assertRaisesRegex(ValueError, "no candidates were evaluated"):
            select_candidate("bridge", 6, self.required, {})

    def test_mse_is_restricted_to_required_even_with_extra_rows(self):
        # "A" scores an extra row outside `required`; it must not affect pooled MSE.
        frame = self._complete_frame([1.0, 1.0, 1.0])
        extra = _frame([{"fold_id": 9, "h": 6, "origin": "2001-01-31",
                          "target_value": 0.0, "forecast": 1000.0}])
        evaluations = {"A": pd.concat([frame, extra], ignore_index=True)}
        result = select_candidate("bridge", 6, self.required, evaluations)
        self.assertAlmostEqual(result.pooled_mse, 1.0)


class FreezeGuardTests(unittest.TestCase):
    def setUp(self):
        self.required = {(0, 6, pd.Timestamp("2000-01-31"))}
        frame = _frame([{"fold_id": 0, "h": 6, "origin": "2000-01-31",
                          "target_value": 0.0, "forecast": 1.0}])
        self.result = select_candidate("bridge", 6, self.required, {"A": frame})

    def test_freeze_then_verify_passes_with_same_params(self):
        frozen = freeze_selection(self.result, candidate_params={"ar_lags": [0], "market_lag_count": 1})
        verify_freeze(frozen, candidate_id="A", candidate_params={"ar_lags": [0], "market_lag_count": 1})

    def test_verify_rejects_a_different_candidate(self):
        frozen = freeze_selection(self.result, candidate_params={"ar_lags": [0], "market_lag_count": 1})
        with self.assertRaisesRegex(ValueError, "frozen candidate is"):
            verify_freeze(frozen, candidate_id="B", candidate_params={"ar_lags": [0], "market_lag_count": 1})

    def test_verify_rejects_changed_parameters_under_the_same_candidate_id(self):
        frozen = freeze_selection(self.result, candidate_params={"ar_lags": [0], "market_lag_count": 1})
        with self.assertRaisesRegex(ValueError, "do not match the frozen configuration"):
            verify_freeze(frozen, candidate_id="A", candidate_params={"ar_lags": [0], "market_lag_count": 3})


if __name__ == "__main__":
    unittest.main()
