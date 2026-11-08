"""The run matrix: sizes, pairing, ordering and spec validation."""
import dataclasses
import math
import unittest

import pandas as pd

from abacus_core.model.run_specs import (
    CASES, RunSpec, budget_hours, enumerate_runs, select_arms, test_fold_ids,
)
from abacus_core.seeding import SEEDS
from abacus_core.timing import TimingPolicy, build_monthly_folds, scoreable_validation_origins

SMALL = {"hidden": 4, "lr": 3e-3, "dropout": 0.1, "epochs": 2}


class RunMatrixTests(unittest.TestCase):
    def test_base_arm1_matrix_under_amendment_3(self):
        # #72: 2 cases × 4 h × Arm 1 × 5 seeds × 64 folds
        runs = enumerate_runs(horizons=(1, 3, 6, 12), fold_ids=range(64), arms=("arm1",))
        self.assertEqual(len(runs), 2_560)
        self.assertEqual(len(set(runs)), len(runs))
        self.assertEqual(list(runs), sorted(runs))
        self.assertEqual({r.seed for r in runs}, set(SEEDS))
        self.assertTrue(all(r.lam == 0.0 for r in runs if r.case == "cpi_only"))
        self.assertTrue(all(r.lam > 0.0 for r in runs if r.case == "forecast_all"))

    def test_core_matrix_matches_pr_18_1(self):                       # 2 × 4 × 5 arms × 5 seeds × 64 folds
        arms = tuple(f"arm{i}" for i in range(1, 6))
        self.assertEqual(len(enumerate_runs(horizons=(1, 3, 6, 12), fold_ids=range(64), arms=arms)), 12_800)

    def test_budget_reproduces_pr_18_2(self):                         # 14,080 fits at 20/30/60/120 s per fit
        hours = [round(budget_hours(14_080, s), 1) for s in (20, 30, 60, 120)]
        self.assertEqual(hours, [78.2, 117.3, 234.7, 469.3])

    def test_cases_are_paired(self):                                  # #77: same (arm, h, fold, seed) in both cases
        runs = enumerate_runs(horizons=(1, 6), fold_ids=range(3))
        key = lambda r: (r.arm, r.horizon, r.fold_id, r.seed)
        by_case = {c: sorted(key(r) for r in runs if r.case == c) for c in CASES}
        self.assertEqual(by_case["cpi_only"], by_case["forecast_all"])
        self.assertEqual(len(by_case["cpi_only"]), len(runs) // 2)

    def test_runs_are_ordered_by_fold_first(self):                    # a fold's inputs are built once
        runs = enumerate_runs(horizons=(1, 6), fold_ids=range(2))
        keys = [(r.horizon, r.fold_id) for r in runs]
        self.assertEqual(keys, sorted(keys))

    def test_spec_validation(self):
        bad = [
            dict(case="cpi_only", lam=0.2), dict(case="forecast_all", lam=0.0), dict(case="both"),
            dict(horizon=2), dict(fold_id=-1), dict(seed=-1), dict(seed=1.0), dict(hidden=0),
            dict(lr=0.0), dict(dropout=1.0), dict(lam=math.nan, case="forecast_all"),
            dict(arm="Arm5"), dict(arm="../escaped"), dict(arm="arm6"), dict(epochs=0), dict(epochs=2.0),
        ]
        base = dict(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0, **SMALL)
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                RunSpec(**(base | change))

    def test_duplicate_fold_ids_raise(self):
        with self.assertRaises(ValueError):
            enumerate_runs(horizons=(1,), fold_ids=(3, 3))


MONTHS = pd.date_range("1990-01-31", "2025-12-31", freq="ME")


def folds_for(h, *, test_months=3, years=10):
    policy = TimingPolicy(mode="rolling", rolling_window_years=years, validation_months=0, test_months=test_months,
                          embargo_months=max(3, h - 1), purge_months=h, rolling_status="verified")
    return build_monthly_folds(MONTHS, policy, n_folds=None, min_train_months=1)


class FoldSelectorTests(unittest.TestCase):
    def test_quarterly_test_ids_keep_their_original_numbers(self):
        for h in (1, 3, 6, 12):
            with self.subTest(h=h):
                ids = test_fold_ids(folds_for(h))
                self.assertEqual(ids, tuple(range(40, 104)))
                self.assertEqual(len(enumerate_runs(horizons=(h,), fold_ids=ids)), 2 * 5 * 64)

    def test_annual_test_ids(self):
        ids = test_fold_ids(folds_for(1, test_months=12))
        self.assertEqual(ids, tuple(range(10, 26)))
        self.assertEqual(len(enumerate_runs(horizons=(1, 3, 6, 12), fold_ids=ids)), 640)

    def test_eligible_validation_counts_and_exclusions(self):
        expected = {1: {39}, 3: {39}, 6: {38, 39}, 12: {36, 37, 38, 39}}
        for h, excluded in expected.items():
            with self.subTest(h=h):
                folds = folds_for(h)
                eligible = scoreable_validation_origins(folds, h).fold_ids   # PR-3.14's trim, as the notebook enumerates it
                self.assertEqual(set(eligible), set(range(40)) - excluded)
                self.assertEqual(len(enumerate_runs(horizons=(h,), fold_ids=eligible)), 2 * 5 * (40 - len(excluded)))
                self.assertEqual(set(range(40)) | set(test_fold_ids(folds)), {f.fold_id for f in folds})

    def test_empty_input(self):
        self.assertEqual(test_fold_ids(()), ())

    def test_duplicate_ids_raise(self):
        folds = folds_for(1)
        dup = folds + (dataclasses.replace(folds[5]),)
        with self.assertRaises(ValueError):
            test_fold_ids(dup)

    def test_block_crossing_2010_raises(self):
        crossing = folds_for(1, test_months=7)           # seven-month blocks from 2000-01 do not tile 2010-01
        straddle = [f for f in crossing if f.month_ends[f.test_positions[0]] < pd.Timestamp("2010-01-01")
                    <= f.month_ends[f.test_positions[-1]]]
        self.assertTrue(straddle, "fixture must contain a block crossing 2010")
        with self.assertRaises(ValueError):
            test_fold_ids(crossing)

    def test_block_past_study_end_raises(self):
        long = pd.date_range("1990-01-31", "2026-03-31", freq="ME")
        policy = TimingPolicy(mode="rolling", rolling_window_years=10, validation_months=0, test_months=3,
                              embargo_months=3, purge_months=1, rolling_status="verified")
        with self.assertRaises(ValueError):
            test_fold_ids(build_monthly_folds(long, policy, n_folds=None, min_train_months=1))

    def test_blocks_are_sorted_by_fold_id(self):
        folds = folds_for(1)
        self.assertEqual(test_fold_ids(folds[::-1]), tuple(range(40, 104)))


class SelectArmsTests(unittest.TestCase):
    ALL = enumerate_runs(horizons=(6,), fold_ids=(0, 1), arms=("arm1", "arm2", "arm5"))

    def test_unset_keeps_every_spec(self):
        self.assertEqual(select_arms(self.ALL, None), self.ALL)

    def test_a_subset_keeps_both_cases_of_each_selected_arm_only(self):
        for text, arms in (("1", {"arm1"}), ("1,5", {"arm1", "arm5"}), (" 5 , 1 ", {"arm1", "arm5"})):
            with self.subTest(text=text):
                chosen = select_arms(self.ALL, text)
                self.assertEqual({r.arm for r in chosen}, arms)
                self.assertEqual({r.case for r in chosen}, set(CASES))
                self.assertEqual(chosen, tuple(r for r in self.ALL if r.arm in arms))

    def test_bad_values_raise(self):
        for text in ("", " ", "1,", ",1", "1,,2", "0", "6", "arm1", "x", "1,1", "1.5", "-1", "+1", "01"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "ABACUS_6A_ARMS"):
                select_arms(self.ALL, text)

    def test_an_arm_the_matrix_lacks_raises(self):
        with self.assertRaisesRegex(ValueError, "ABACUS_6A_ARMS.*arm3"):
            select_arms(self.ALL, "1,3")


if __name__ == "__main__":
    unittest.main()
