"""Contract tests for the tuning search-plan records (Task 6a.1.1)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import unittest

import pandas as pd

from abacus_core import timing
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.tuning import protocol
from abacus_core.tuning.protocol import (
    APPROVED_DIGESTS,
    FIRST_TEST_FOLD_ID,
    HORIZONS,
    OOS_SEEDS,
    SUPERVISIONS,
    VALIDATION_SEEDS,
    Cell,
    CrossBlock,
    Inheritance,
    Readiness,
    Round,
    SearchPlan,
    all_cells,
    compute_fit_count,
    ensure_validation_boundary,
    plan_readiness,
    retained_count,
    round_fold_ids,
    scoring_fold_masks,
    scoring_membership,
)

# Pinned digests.  A change to any field of an approved record, or to the
# canonical payload, must fail here rather than silently redefine the budget.
BASELINE_DIGEST = "dcea30990de94725990ede6f53f7158d7190caf77f7548c18ca038f226da6f81"
SCENARIO_1_DIGEST = "324c8b43f5bc2687b03c97fed48c7fe3d105d2320f7c5bf693a2050739275aa5"
SCENARIO_2_DIGEST = "08de3267eeaf6d6e6368e3f2d1b8407ecb5b01a6dfaa20de0bff2e5b6749ff27"

#: The approved per-cell neural inventory of spec A.11.1 and A.13.
CONFIGS_PER_CELL = {
    cell: (22 if cell.supervision == "cpi_only" else 28) for cell in all_cells()
}


class ApprovedRecordsTest(unittest.TestCase):
    def test_digests_are_stable_and_distinct(self) -> None:
        digests = (
            SearchPlan.baseline().digest,
            SearchPlan.scenario_1().digest,
            SearchPlan.scenario_2().digest,
        )
        self.assertEqual(digests, (BASELINE_DIGEST, SCENARIO_1_DIGEST, SCENARIO_2_DIGEST))
        self.assertEqual(len(set(digests)), 3)
        self.assertEqual(APPROVED_DIGESTS, digests)
        for digest in digests:
            self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")

    def test_rebuilding_a_record_reproduces_its_digest(self) -> None:
        self.assertEqual(SearchPlan.baseline().digest, SearchPlan.baseline().digest)
        self.assertEqual(SearchPlan.scenario_2().digest, SearchPlan.scenario_2().digest)

    def test_all_three_records_validate(self) -> None:
        for record in (SearchPlan.baseline(), SearchPlan.scenario_1(), SearchPlan.scenario_2()):
            self.assertIs(record.validate(), record)

    def test_only_the_baseline_is_active(self) -> None:
        self.assertTrue(SearchPlan.baseline().active)
        self.assertFalse(SearchPlan.scenario_1().active)
        self.assertFalse(SearchPlan.scenario_2().active)
        self.assertEqual(plan_readiness(SearchPlan.baseline()).state, "ready")
        for inactive in (SearchPlan.scenario_1(), SearchPlan.scenario_2()):
            readiness = plan_readiness(inactive)
            self.assertEqual(readiness.state, "blocked")
            self.assertTrue(any("inactive" in reason for reason in readiness.reasons))
            with self.assertRaises(ContractViolation):
                inactive.require_active()
            with self.assertRaises(ContractViolation):
                readiness.require()

    def test_records_are_immutable(self) -> None:
        record = SearchPlan.baseline()
        with self.assertRaises(FrozenInstanceError):
            record.name = "tampered"  # type: ignore[misc]

    def test_baseline_contents(self) -> None:
        record = SearchPlan.baseline()
        self.assertEqual(record.name, "baseline")
        self.assertEqual(record.cells, all_cells())
        self.assertEqual(len(record.cells), len(HORIZONS) * len(SUPERVISIONS))
        self.assertEqual(record.rounds, (Round(folds=40, seeds=(0, 1, 2), configs=200),))
        self.assertIsNone(record.finalists_per_cell)
        self.assertEqual(record.inheritance_map, ())
        self.assertEqual(record.cross_block.combinations, 12)
        self.assertEqual(record.cross_block.additional_combinations, 10)

    def test_scenario_1_ladder(self) -> None:
        record = SearchPlan.scenario_1()
        self.assertEqual(record.cells, all_cells())
        self.assertEqual(
            [(item.folds, item.seeds) for item in record.rounds],
            [(10, (0,)), (20, (0, 1)), (40, (0, 1, 2))],
        )
        self.assertEqual(record.finalists_per_cell, 6)
        self.assertEqual(record.inheritance_map, ())
        self.assertEqual(record.cross_block.combinations, 12)

    def test_scenario_2_tunes_two_horizons_and_inherits_the_others(self) -> None:
        record = SearchPlan.scenario_2()
        self.assertEqual({cell.horizon for cell in record.cells}, {3, 6})
        self.assertEqual(len(record.cells), 4)
        self.assertEqual(record.finalists_per_cell, 6)
        inherited = {(item.child.horizon, item.source.horizon) for item in record.inheritance_map}
        self.assertEqual(inherited, {(1, 3), (12, 6)})
        self.assertEqual(len(record.inheritance_map), 4)
        for item in record.inheritance_map:
            self.assertEqual(item.child.supervision, item.source.supervision)
            self.assertNotIn(item.child, record.cells)

    def test_to_dict_carries_the_digest(self) -> None:
        payload = SearchPlan.scenario_2().to_dict()
        self.assertEqual(payload["digest"], SCENARIO_2_DIGEST)
        self.assertEqual(payload["schema"], protocol.PLAN_SCHEMA)
        self.assertEqual(payload["finalists_per_cell"], 6)


class RefusalTest(unittest.TestCase):
    def test_tampered_field_changes_the_digest_and_is_refused(self) -> None:
        baseline = SearchPlan.baseline()
        for tampered in (
            replace(baseline, finalists_per_cell=6),
            replace(baseline, name="baseline-prime"),
            replace(baseline, rounds=(Round(folds=20, seeds=(0, 1, 2), configs=200),)),
        ):
            self.assertNotEqual(tampered.digest, baseline.digest)
            with self.assertRaises(ContractViolation):
                tampered.validate()
            with self.assertRaises(ContractViolation):
                compute_fit_count(tampered)

    def test_unapproved_digest_is_refused(self) -> None:
        scenario_2 = SearchPlan.scenario_2()
        forged = replace(scenario_2, cells=all_cells(), inheritance_map=())
        self.assertNotEqual(forged.digest, scenario_2.digest)
        self.assertNotIn(forged.digest, APPROVED_DIGESTS)
        with self.assertRaises(ContractViolation):
            forged.validate()
        self.assertEqual(plan_readiness(forged).state, "blocked")
        with self.assertRaises(ContractViolation):
            plan_readiness(forged).require()

    def test_invalid_cells_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            Cell(horizon=2, supervision="cpi_only")
        with self.assertRaises(ContractViolation):
            Cell(horizon=1, supervision="both")  # type: ignore[arg-type]
        with self.assertRaises(ContractViolation):
            Cell(horizon=True, supervision="cpi_only")  # type: ignore[arg-type]
        self.assertEqual(Cell(horizon=6, supervision="forecast_all").cell_id, "h6-forecast_all")

    def test_invalid_rounds_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            Round(folds=7, seeds=(0,), configs=10)
        with self.assertRaises(ContractViolation):
            Round(folds=10, seeds=(), configs=10)
        with self.assertRaises(ContractViolation):
            Round(folds=10, seeds=(3,), configs=10)
        with self.assertRaises(ContractViolation):
            Round(folds=10, seeds=(1, 0), configs=10)
        with self.assertRaises(ContractViolation):
            Round(folds=10, seeds=(0,), configs=0)

    def test_non_nested_rounds_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            SearchPlan(
                name="bad",
                active=False,
                cells=all_cells(),
                rounds=(
                    Round(folds=20, seeds=(0, 1), configs=10),
                    Round(folds=10, seeds=(0,), configs=5),
                ),
                finalists_per_cell=6,
                inheritance_map=(),
                cross_block=CrossBlock(2, 2, (15, 20, 30), 2),
            )

    def test_unsorted_cells_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            SearchPlan(
                name="bad",
                active=False,
                cells=tuple(reversed(all_cells())),
                rounds=(Round(folds=10, seeds=(0,), configs=10),),
                finalists_per_cell=None,
                inheritance_map=(),
                cross_block=CrossBlock(2, 2, (15, 20, 30), 2),
            )

    def test_inheritance_of_a_tuned_cell_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            SearchPlan(
                name="bad",
                active=False,
                cells=(Cell(3, "cpi_only"),),
                rounds=(Round(folds=10, seeds=(0,), configs=10),),
                finalists_per_cell=None,
                inheritance_map=(Inheritance(Cell(3, "cpi_only"), Cell(3, "cpi_only")),),
                cross_block=CrossBlock(2, 2, (15, 20, 30), 2),
            )

    def test_readiness_requires_consistent_reasons(self) -> None:
        with self.assertRaises(ContractViolation):
            Readiness(state="ready", reasons=("why",))
        with self.assertRaises(ContractViolation):
            Readiness(state="blocked")


class FitBudgetTest(unittest.TestCase):
    def test_the_same_function_reproduces_all_three_budgets(self) -> None:
        self.assertEqual(compute_fit_count(SearchPlan.baseline()), 24_000)
        self.assertEqual(compute_fit_count(SearchPlan.scenario_1()), 11_760)
        self.assertEqual(compute_fit_count(SearchPlan.scenario_2()), 5_880)
        for value in (
            compute_fit_count(SearchPlan.baseline()),
            compute_fit_count(SearchPlan.scenario_1()),
            compute_fit_count(SearchPlan.scenario_2()),
        ):
            self.assertIsInstance(value, int)

    def test_the_per_cell_inventory_drives_the_same_numbers(self) -> None:
        self.assertEqual(compute_fit_count(SearchPlan.baseline(), CONFIGS_PER_CELL), 24_000)
        self.assertEqual(compute_fit_count(SearchPlan.scenario_1(), CONFIGS_PER_CELL), 11_760)
        scenario_2 = SearchPlan.scenario_2()
        self.assertEqual(
            compute_fit_count(scenario_2, {cell: CONFIGS_PER_CELL[cell] for cell in scenario_2.cells}),
            5_880,
        )

    def test_a_mismatched_inventory_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            compute_fit_count(SearchPlan.baseline(), {cell: 10 for cell in all_cells()})
        with self.assertRaises(ContractViolation):
            compute_fit_count(SearchPlan.baseline(), {all_cells()[0]: 22})
        with self.assertRaises(ContractViolation):
            compute_fit_count(SearchPlan.scenario_2(), CONFIGS_PER_CELL)

    def test_halving_ladder_matches_the_spec_tables(self) -> None:
        scenario_1 = SearchPlan.scenario_1()
        ladder = []
        counts = dict(CONFIGS_PER_CELL)
        last = len(scenario_1.rounds) - 1
        for index, round_ in enumerate(scenario_1.rounds):
            ladder.append(sum(counts.values()))
            counts = {
                cell: retained_count(scenario_1, value, final_round=index + 1 == last)
                for cell, value in counts.items()
            }
        self.assertEqual(ladder, [200, 100, 48])
        scenario_2 = SearchPlan.scenario_2()
        counts_2 = {cell: CONFIGS_PER_CELL[cell] for cell in scenario_2.cells}
        ladder_2 = []
        last_2 = len(scenario_2.rounds) - 1
        for index, _ in enumerate(scenario_2.rounds):
            ladder_2.append(sum(counts_2.values()))
            counts_2 = {
                cell: retained_count(scenario_2, value, final_round=index + 1 == last_2)
                for cell, value in counts_2.items()
            }
        self.assertEqual(ladder_2, [100, 50, 24])

    def test_retained_count_never_jumps_to_one(self) -> None:
        plan = SearchPlan.scenario_1()
        self.assertEqual(retained_count(plan, 22, final_round=False), 11)
        self.assertEqual(retained_count(plan, 28, final_round=False), 14)
        self.assertEqual(retained_count(plan, 11, final_round=True), 6)
        self.assertEqual(retained_count(plan, 4, final_round=True), 4)
        self.assertEqual(retained_count(SearchPlan.baseline(), 200, final_round=True), 200)
        with self.assertRaises(ContractViolation):
            retained_count(plan, 0, final_round=False)


class FoldSubsetTest(unittest.TestCase):
    def test_evenly_spaced_and_nested(self) -> None:
        self.assertEqual(round_fold_ids(Round(10, (0,), 10)), (0, 4, 8, 12, 16, 20, 24, 28, 32, 36))
        self.assertEqual(round_fold_ids(Round(20, (0,), 10))[0:3], (0, 2, 4))
        self.assertEqual(round_fold_ids(Round(40, (0,), 10)), tuple(range(FIRST_TEST_FOLD_ID)))
        self.assertTrue(set(round_fold_ids(Round(10, (0,), 10))) < set(round_fold_ids(Round(20, (0,), 10))))
        self.assertTrue(set(round_fold_ids(Round(20, (0,), 10))) < set(round_fold_ids(Round(40, (0,), 10))))

    def test_validation_seeds_and_oos_seeds_are_separate(self) -> None:
        self.assertEqual(VALIDATION_SEEDS, (0, 1, 2))
        self.assertEqual(OOS_SEEDS, (0, 1, 2, 3, 4))
        self.assertNotEqual(VALIDATION_SEEDS, OOS_SEEDS)


def quarterly_folds(horizon: int, test_months: int = 3) -> tuple[timing.FoldWindow, ...]:
    """Amendment 3's registered rolling geometry on the notebook's own grid."""
    declared = timing.TimingPolicy(
        mode="rolling",
        rolling_window_years=10,
        validation_months=0,
        test_months=test_months,
        embargo_months=max(3, horizon - 1),
        purge_months=horizon,
        stage_id="3.1.2",
        rolling_status="verified",
    )
    index = pd.date_range("1990-01-31", periods=432, freq="ME")       # 1990-01 .. 2025-12
    return timing.build_monthly_folds(index, declared, n_folds=None, min_train_months=1)


class ScoringMembershipTest(unittest.TestCase):
    """PR-3.14's whole-quarter trim, and only it, decides the scored origins."""

    #: horizons -> scored validation origins (the registered counts).
    REGISTERED = {1: 117, 3: 117, 6: 114, 12: 108}

    def test_the_registered_counts_come_from_the_timing_trim(self) -> None:
        for horizon, expected in self.REGISTERED.items():
            with self.subTest(horizon=horizon):
                folds = quarterly_folds(horizon)
                membership = scoring_membership(folds, horizon)
                self.assertEqual(len(membership.positions), expected)
                self.assertEqual(len(membership.origins), expected)
                self.assertEqual(
                    membership, timing.scoreable_validation_origins(folds, horizon)
                )

    def test_h1_drops_the_whole_of_2009q4_rather_than_two_late_origins(self) -> None:
        """The discriminating case: a per-origin label-endpoint cutoff keeps 119.

        At h = 1 the labels of 2009-10 and 2009-11 are 2009-11 and 2009-12, both
        inside the 2009-12 bound, so an origin-by-origin rule scores them.  The
        registered rule trims whole quarters, so 2009Q4 goes entirely and the
        membership ends at 2009-09 with 117 origins.
        """
        membership = scoring_membership(quarterly_folds(1), 1)
        months = [str(pd.Period(origin, freq="M")) for origin in membership.origins]
        self.assertEqual([month for month in ("2009-10", "2009-11") if month in months], [])
        self.assertEqual(months[-1], "2009-09")
        self.assertEqual(len(months), 117)
        self.assertEqual(len(months) + 2, 119)      # what a per-origin cutoff would keep

    def test_no_test_fold_and_no_post_bound_origin_enters_the_membership(self) -> None:
        for horizon in self.REGISTERED:
            with self.subTest(horizon=horizon):
                membership = scoring_membership(quarterly_folds(horizon), horizon)
                self.assertTrue(
                    all(fold_id < FIRST_TEST_FOLD_ID for fold_id in membership.fold_ids)
                )
                self.assertLess(max(membership.origins), pd.Timestamp("2010-01-01"))

    def test_a_membership_that_would_score_a_test_fold_is_refused(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "in the test period"):
            scoring_membership(quarterly_folds(1), 1, label_bound="2010-12")

    def test_a_straddling_fold_is_refused_by_the_timing_rule(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "origins on both sides"):
            scoring_membership(quarterly_folds(1, test_months=2), 1)

    def test_the_fold_masks_cover_exactly_the_membership(self) -> None:
        folds = quarterly_folds(1)
        membership = scoring_membership(folds, 1)
        masks = scoring_fold_masks(membership, folds)
        self.assertEqual(tuple(sorted(masks)), membership.fold_ids)
        self.assertNotIn(39, masks)                       # 2009Q4 is not scoreable at h = 1
        self.assertEqual(sum(sum(mask) for mask in masks.values()), 117)
        self.assertTrue(all(all(mask) for mask in masks.values()))
        self.assertEqual(masks[0], (True, True, True))

    def test_the_fold_geometry_is_not_altered(self) -> None:
        folds = quarterly_folds(6)
        before = [
            (fold.fold_id, fold.train_positions, fold.test_positions, fold.purge_positions,
             fold.embargo_positions, fold.policy_identity)
            for fold in folds
        ]
        scoring_membership(folds, 6)
        after = [
            (fold.fold_id, fold.train_positions, fold.test_positions, fold.purge_positions,
             fold.embargo_positions, fold.policy_identity)
            for fold in folds
        ]
        self.assertEqual(before, after)


class ValidationBoundaryTest(unittest.TestCase):
    def test_validation_folds_pass(self) -> None:
        ensure_validation_boundary((0, 1, 39))
        ensure_validation_boundary(())

    def test_test_fold_ids_are_refused(self) -> None:
        for fold_id in (40, 41, 103):
            with self.assertRaises(ContractViolation):
                ensure_validation_boundary((0, fold_id))
        with self.assertRaises(ContractViolation):
            ensure_validation_boundary((-1,))
        with self.assertRaises(ContractViolation):
            ensure_validation_boundary((1.0,))  # type: ignore[arg-type]

    def test_future_label_endpoints_are_refused(self) -> None:
        ensure_validation_boundary((0,), label_endpoints=("2009-12", pd.Timestamp("2009-12-31")))
        for endpoint in ("2010-01", pd.Period("2010-01", freq="M"), pd.Timestamp("2010-06-30")):
            with self.assertRaises(ContractViolation):
                ensure_validation_boundary((0,), label_endpoints=(endpoint,))
        with self.assertRaises(ContractViolation):
            ensure_validation_boundary((0,), label_endpoints=(object(),))


if __name__ == "__main__":
    unittest.main()
