"""The run matrix: sizes, pairing, ordering and spec validation."""
import math
import unittest

from abacus_core.model.run_specs import CASES, RunSpec, budget_hours, enumerate_runs
from abacus_core.seeding import SEEDS

SMALL = {"hidden": 4, "lr": 3e-3, "dropout": 0.1, "epochs": 2}


class RunMatrixTests(unittest.TestCase):
    def test_base_arm1_matrix_under_amendment_3(self):               # #72: 2 cases × 4 h × Arm 1 × 5 seeds × 64 folds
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


if __name__ == "__main__":
    unittest.main()
