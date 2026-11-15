"""The run matrix: sizes, pairing, ordering and spec validation."""
import dataclasses
import math
import unittest

import pandas as pd

from abacus_core.model.run_specs import (
    CASES, DF_FLOOR, DF_FLOORS, VALIDATION_SEEDS, RunSpec, budget_hours, enumerate_runs, test_fold_ids,
)
from abacus_core.model import fold_fit, run_specs
from abacus_core.seeding import SEEDS
from abacus_core.timing import TimingPolicy, build_monthly_folds, scoreable_validation_origins

SMALL = {"hidden": 16, "lr": 3e-3, "dropout": 0.1, "epochs": 20}   # the smallest approved model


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

    def test_validation_seeds_are_the_first_three_oos_seeds(self):     # DU-007: validation 0/1/2, OOS 0-4
        self.assertEqual(VALIDATION_SEEDS, (0, 1, 2))
        self.assertLess(set(VALIDATION_SEEDS), set(SEEDS))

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

    def base(self, **change):
        return RunSpec(**(dict(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0) | change))

    def test_default_spec_carries_todays_head_and_floor(self):        # A4 and the 3.1.2 floor
        s = self.base()
        self.assertEqual((s.short_lag_count, s.volatility_window, s.df_floor), (3, 12, 30))
        self.assertEqual((DF_FLOOR, DF_FLOORS), (30, (15, 20, 30)))

    def test_rejects_unapproved_df_floor(self):                       # spec A.3: 15, 20 or 30 only
        for floor in (25, 30.0, True):
            with self.subTest(floor=floor), self.assertRaises(ValueError):
                self.base(df_floor=floor)

    def test_rejects_short_lags_outside_ladder(self):                  # DU-005's bounds
        for change in (dict(short_lag_count=0), dict(short_lag_count=13), dict(short_lag_count=3.0), dict(short_lag_count=True),
                       dict(volatility_window=1), dict(volatility_window=13), dict(volatility_window=6.0), dict(volatility_window=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.base(**change)

    def test_accepts_every_approved_head_and_only_those(self):        # spec A.7.1, inside DU-005's bounds
        for lags, window in fold_fit.APPROVED_HEADS:
            with self.subTest(head=(lags, window)):
                self.base(short_lag_count=lags, volatility_window=window)
        for lags, window in ((2, 5), (12, 2), (1, 2), (12, 12), (3, 7)):
            with self.subTest(head=(lags, window)), self.assertRaisesRegex(ValueError, "approved head"):
                self.base(short_lag_count=lags, volatility_window=window)

    def test_rates_must_be_floats(self):                                # a bool or int compares equal but is not canonical
        for change in (dict(dropout=0), dict(dropout=False), dict(lam=False), dict(lam=0),
                       dict(case="forecast_all", lam=True), dict(lr=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.base(**change)

    def test_hyperparameters_include_head_and_floor(self):
        s = self.base(short_lag_count=6, volatility_window=6, df_floor=15)
        self.assertEqual({k: s.hyperparameters[k] for k in ("short_lag_count", "volatility_window", "df_floor")},
                         {"short_lag_count": 6, "volatility_window": 6, "df_floor": 15})

    def test_enumerate_runs_passes_head_and_floor(self):
        runs = enumerate_runs(horizons=(1,), fold_ids=(0,), short_lag_count=6, volatility_window=6, df_floor=20)
        self.assertEqual({(r.short_lag_count, r.volatility_window, r.df_floor) for r in runs}, {(6, 6, 20)})

    def test_rejects_hyperparameters_tuning_does_not_approve(self):  # spec A.10, A.11.1: fold_fit's sets
        for change in (dict(hidden=24), dict(hidden=4), dict(epochs=30), dict(epochs=2), dict(lr=2e-3),
                       dict(dropout=0.2), dict(case="forecast_all", lam=0.3)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "approved"):
                self.base(**change)

    def test_accepts_every_approved_value(self):
        for name, values in (("hidden", fold_fit.APPROVED_WIDTHS), ("epochs", fold_fit.APPROVED_EPOCHS),
                             ("lr", fold_fit.APPROVED_LEARNING_RATES), ("dropout", fold_fit.APPROVED_DROPOUTS)):
            for value in values:
                with self.subTest(name=name, value=value):
                    self.base(**{name: value})
        for lam in fold_fit.APPROVED_LAMBDAS - {0.0}:
            with self.subTest(lam=lam):
                self.base(case="forecast_all", lam=lam)

    def test_approved_values_have_one_home(self):                     # run_specs reads fold_fit's, never a copy
        self.assertEqual(DF_FLOORS, tuple(sorted(fold_fit.APPROVED_DF_FLOORS)))
        for name in ("APPROVED_HEADS", "APPROVED_WIDTHS", "APPROVED_EPOCHS", "APPROVED_LEARNING_RATES", "APPROVED_DROPOUTS",
                     "APPROVED_LAMBDAS"):
            with self.subTest(name=name):
                self.assertIs(getattr(run_specs, name), getattr(fold_fit, name))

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


if __name__ == "__main__":
    unittest.main()
