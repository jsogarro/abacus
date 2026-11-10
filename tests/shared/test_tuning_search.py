"""Execution-engine tests: the multi-round driver, cache keys and the CLI.

The runner here is synthetic and deterministic.  Nothing in this file fits a real
model, reads data or claims a forecast result; the point is that one code path
serves the one-round baseline and the three-round scenario, and that the plan's
own fields drive the retention.
"""

from __future__ import annotations

from dataclasses import replace
import io
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pandas as pd

from abacus_core import timing
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.tuning import cli, search
from abacus_core.tuning.protocol import (
    Cell,
    SearchPlan,
    all_cells,
    compute_fit_count,
    plan_readiness,
)
from abacus_core.tuning.search import (
    RESULT_KEY_SCHEMA,
    HeadScreenRecord,
    ResultCache,
    ResultKey,
    ResultRecord,
    plan_stage_sequence,
    run_plan,
)

#: The registered quarterly geometry (Amendment 3), cached per horizon because
#: building 104 folds four times per test is pure overhead.
_GEOMETRY: dict[int, tuple[timing.FoldWindow, ...]] = {}


def quarterly_geometry(horizon: int) -> tuple[timing.FoldWindow, ...]:
    """Amendment 3's registered rolling geometry, the one PR-3.14 was frozen against."""
    cached = _GEOMETRY.get(horizon)
    if cached is None:
        declared = timing.TimingPolicy(
            mode="rolling",
            rolling_window_years=10,
            validation_months=0,
            test_months=3,
            embargo_months=max(3, horizon - 1),
            purge_months=horizon,
            stage_id="3.1.2",
            rolling_status="verified",
        )
        index = pd.date_range("1990-01-31", periods=432, freq="ME")   # 1990-01 .. 2025-12
        cached = timing.build_monthly_folds(index, declared, n_folds=None, min_train_months=1)
        _GEOMETRY[horizon] = cached
    return cached


def config_values(count: int) -> dict[str, float]:
    """Configurations whose pooled ensemble MSE is ``index ** 2``."""
    return {f"c{index:02d}": float(index) for index in range(count)}


class SyntheticRunner:
    """Deterministic stand-in for a fold fit: loss is the configuration's value."""

    def __init__(
        self,
        values: dict[str, float],
        *,
        incomplete: frozenset[str] = frozenset(),
        misalign: str | None = None,
        poison_folds: frozenset[int] = frozenset(),
    ) -> None:
        self.values = values
        self.incomplete = incomplete
        self.misalign = misalign
        self.poison_folds = poison_folds
        self.calls: list[tuple[str, str, int, tuple[int, ...]]] = []

    def fold_windows(self, horizon: int) -> tuple[timing.FoldWindow, ...]:
        return quarterly_geometry(horizon)

    def run(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
    ) -> ResultRecord:
        self.calls.append((cell.cell_id, config_id, seed, folds))
        window = {item.fold_id: item for item in self.fold_windows(cell.horizon)}[folds[0]]
        count = len(window.test_positions)
        value = np.inf if folds[0] in self.poison_folds else self.values[config_id]
        forecast = np.full(count, value, dtype=np.float64)
        labels = np.zeros(count, dtype=np.float64)
        mask = np.ones(count, dtype=bool)
        returned_cell = Cell(horizon=1, supervision="cpi_only") if self.misalign == "cell" else cell
        returned_config = "c99" if self.misalign == "config" else config_id
        return ResultRecord(
            cell=returned_cell,
            config_id=returned_config,
            seed=seed,
            folds=folds,
            predictions=forecast,
            labels=labels,
            mask=mask,
            complete=config_id not in self.incomplete,
        )


def configs_for(plan: SearchPlan, count: int) -> dict[Cell, tuple[str, ...]]:
    return {cell: tuple(config_values(count)) for cell in plan.cells}


class BaselineDriverTest(unittest.TestCase):
    def test_one_round_selects_from_every_configuration(self) -> None:
        plan = SearchPlan.baseline()
        runner = SyntheticRunner(config_values(3))
        run = run_plan(plan, runner, configs_for(plan, 3))

        self.assertEqual(len(run.rounds), 1)
        self.assertEqual(run.plan_digest, plan.digest)
        for selection in run.selections:
            self.assertEqual(selection.candidate_id, "c00")
            self.assertEqual(selection.finalists, ("c00", "c01", "c02"))
            self.assertEqual(selection.evaluated, ("c00", "c01", "c02"))
            self.assertAlmostEqual(selection.loss, 0.0)

    def test_one_round_evaluates_every_configuration_at_full_fidelity(self) -> None:
        plan = SearchPlan.baseline()
        runner = SyntheticRunner(config_values(2))
        run = run_plan(plan, runner, configs_for(plan, 2))

        outcome = run.rounds[0]
        self.assertEqual(outcome.folds, tuple(range(40)))
        self.assertEqual(outcome.seeds, (0, 1, 2))
        self.assertEqual(outcome.reused_fits, 0)
        self.assertEqual(outcome.new_fits, 2 * 3 * 40 * len(plan.cells))
        self.assertEqual(len(runner.calls), outcome.new_fits)

    def test_the_stage_sequence_is_attached_to_every_run(self) -> None:
        plan = SearchPlan.baseline()
        run = run_plan(plan, SyntheticRunner(config_values(1)), configs_for(plan, 1))
        self.assertEqual(run.stages, plan_stage_sequence())

    def test_scoring_stops_at_the_registered_whole_quarter_trim(self) -> None:
        """Fold 39 is not scoreable at any horizon, so its non-finite forecast is never pooled.

        The fits still happen — the trim decides scoring membership, not the fit
        budget — so a run that scores fold 39 would raise on the infinite value
        instead of selecting c00 with loss 0.
        """
        plan = SearchPlan.baseline()
        runner = SyntheticRunner(config_values(2), poison_folds=frozenset({39}))
        run = run_plan(plan, runner, configs_for(plan, 2))

        for selection in run.selections:
            self.assertEqual(selection.candidate_id, "c00")
            self.assertAlmostEqual(selection.loss, 0.0)
        self.assertEqual(run.rounds[0].new_fits, 2 * 3 * 40 * len(plan.cells))


class ScenarioDriverTest(unittest.TestCase):
    def test_three_rounds_traverse_the_same_path_and_nest_their_fits(self) -> None:
        plan = SearchPlan.scenario_2()
        runner = SyntheticRunner(config_values(8))
        run = run_plan(plan, runner, configs_for(plan, 8), require_active=False)

        self.assertEqual(len(run.rounds), 3)
        self.assertEqual(
            [(item.new_fits, item.reused_fits) for item in run.rounds],
            [(320, 0), (720, 240), (1920, 960)],
        )
        # Later rounds reuse the fold/seed intersection instead of refitting it:
        # 2,960 unique fits against 4,160 naive per-round products.
        self.assertEqual(sum(item.new_fits for item in run.rounds), 2960)
        self.assertEqual(
            sum(item.new_fits + item.reused_fits for item in run.rounds),
            4160,
        )
        self.assertEqual([len(item.folds) for item in run.rounds], [10, 20, 40])
        self.assertEqual([item.seeds for item in run.rounds], [(0,), (0, 1), (0, 1, 2)])
        per_round = [dict(item.configs_per_cell)[Cell(3, "cpi_only")] for item in run.rounds]
        self.assertEqual(per_round, [8, 6, 6])

    def test_finalists_per_cell_is_honoured(self) -> None:
        plan = SearchPlan.scenario_2()
        run = run_plan(
            plan, SyntheticRunner(config_values(8)), configs_for(plan, 8), require_active=False
        )

        for selection in run.selections:
            self.assertEqual(len(selection.finalists), 6)
            self.assertEqual(selection.finalists, ("c00", "c01", "c02", "c03", "c04", "c05"))
            self.assertEqual(len(selection.evaluated), 8)
            self.assertEqual(selection.candidate_id, "c00")

    def test_a_one_round_and_a_three_round_plan_share_the_stage_sequence(self) -> None:
        baseline = SearchPlan.baseline()
        scenario = SearchPlan.scenario_2()
        baseline_run = run_plan(
            baseline, SyntheticRunner(config_values(2)), configs_for(baseline, 2)
        )
        scenario_run = run_plan(
            scenario, SyntheticRunner(config_values(8)), configs_for(scenario, 8), require_active=False
        )

        self.assertEqual(baseline_run.stages, scenario_run.stages)
        self.assertNotEqual(len(baseline_run.rounds), len(scenario_run.rounds))
        self.assertEqual(
            [stage.name for stage in scenario_run.stages],
            ["head_screen", "initial_profiles", "cross_block"],
        )

    def test_the_run_is_deterministic(self) -> None:
        plan = SearchPlan.scenario_2()
        first_runner = SyntheticRunner(config_values(8))
        second_runner = SyntheticRunner(config_values(8))
        first = run_plan(plan, first_runner, configs_for(plan, 8), require_active=False)
        second = run_plan(plan, second_runner, configs_for(plan, 8), require_active=False)

        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first_runner.calls, second_runner.calls)

    def test_an_incomplete_candidate_cannot_win(self) -> None:
        plan = SearchPlan.scenario_2()
        runner = SyntheticRunner(config_values(8), incomplete=frozenset({"c00"}))
        run = run_plan(plan, runner, configs_for(plan, 8), require_active=False)

        for selection in run.selections:
            self.assertEqual(selection.candidate_id, "c01")
            self.assertNotIn("c00", selection.finalists)


class RefusalTest(unittest.TestCase):
    def test_an_unapproved_plan_is_refused(self) -> None:
        forged = replace(SearchPlan.baseline(), finalists_per_cell=6)
        with self.assertRaises(ContractViolation):
            run_plan(forged, SyntheticRunner(config_values(2)), configs_for(forged, 2))

    def test_the_digest_gate_holds_without_the_activation_requirement(self) -> None:
        forged = replace(SearchPlan.scenario_2(), cells=all_cells(), inheritance_map=())
        with self.assertRaises(ContractViolation):
            run_plan(
                forged,
                SyntheticRunner(config_values(2)),
                configs_for(forged, 2),
                require_active=False,
            )

    def test_an_inactive_plan_is_refused(self) -> None:
        plan = SearchPlan.scenario_1()
        self.assertEqual(plan_readiness(plan).state, "blocked")
        with self.assertRaises(ContractViolation):
            run_plan(plan, SyntheticRunner(config_values(2)), configs_for(plan, 2))

    def test_a_missing_or_extra_cell_is_refused(self) -> None:
        plan = SearchPlan.scenario_2()
        partial = configs_for(plan, 2)
        partial.pop(plan.cells[0])
        with self.assertRaises(ContractViolation):
            run_plan(plan, SyntheticRunner(config_values(2)), partial, require_active=False)

        extra = dict(configs_for(plan, 2))
        extra[Cell(1, "cpi_only")] = ("c00",)
        with self.assertRaises(ContractViolation):
            run_plan(plan, SyntheticRunner(config_values(2)), extra, require_active=False)

    def test_empty_and_duplicate_candidate_lists_are_refused(self) -> None:
        plan = SearchPlan.scenario_2()
        empty = dict(configs_for(plan, 2))
        empty[plan.cells[0]] = ()
        with self.assertRaises(ContractViolation):
            run_plan(plan, SyntheticRunner(config_values(2)), empty, require_active=False)

        duplicated = dict(configs_for(plan, 2))
        duplicated[plan.cells[0]] = ("c00", "c00")
        with self.assertRaises(ContractViolation):
            run_plan(plan, SyntheticRunner(config_values(2)), duplicated, require_active=False)

    def test_a_misaligned_runner_result_is_refused(self) -> None:
        plan = SearchPlan.scenario_2()
        with self.assertRaises(ContractViolation):
            run_plan(
                plan,
                SyntheticRunner(config_values(2), misalign="cell"),
                configs_for(plan, 2),
                require_active=False,
            )
        with self.assertRaises(ContractViolation):
            run_plan(
                plan,
                SyntheticRunner(config_values(2), misalign="config"),
                configs_for(plan, 2),
                require_active=False,
            )


class PerOriginRunner:
    """A deterministic runner whose forecast, labels and mask are chosen per candidate.

    Unlike :class:`SyntheticRunner` a candidate can score a *different* origin set
    or a different label array, which is exactly what the fail-closed rules must
    refuse.
    """

    def __init__(
        self,
        forecasts: dict[str, list[float]],
        *,
        labels: dict[str, list[float]] | None = None,
        masks: dict[str, list[bool]] | None = None,
    ) -> None:
        self.forecasts = {key: np.asarray(value, dtype=np.float64) for key, value in forecasts.items()}
        self.labels = {
            key: np.asarray(value, dtype=np.float64) for key, value in (labels or {}).items()
        }
        self.masks = {
            key: np.asarray(value, dtype=np.bool_) for key, value in (masks or {}).items()
        }
        self.calls: list[tuple[str, str, int, tuple[int, ...]]] = []

    def fold_windows(self, horizon: int) -> tuple[timing.FoldWindow, ...]:
        return quarterly_geometry(horizon)

    def run(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
    ) -> ResultRecord:
        self.calls.append((cell.cell_id, config_id, seed, folds))
        window = {item.fold_id: item for item in self.fold_windows(cell.horizon)}[folds[0]]
        count = len(window.test_positions)
        return ResultRecord(
            cell=cell,
            config_id=config_id,
            seed=seed,
            folds=folds,
            predictions=np.resize(self.forecasts[config_id], count),
            labels=np.resize(self.labels.get(config_id, np.zeros(3)), count),
            mask=np.resize(self.masks.get(config_id, np.ones(3, dtype=bool)), count),
            complete=True,
        )


class FailClosedSelectionTests(unittest.TestCase):
    """The scored origins are the shared membership alone; a partial mask fails closed."""

    def test_a_candidate_cannot_win_by_masking_a_difficult_origin(self) -> None:
        plan = SearchPlan.baseline()
        runner = PerOriginRunner(
            {"c00": [1.0, 1.0, 1.0], "c01": [0.0, 100.0, 100.0]},
            masks={"c01": [True, False, False]},
        )
        run = run_plan(plan, runner, configs_for(plan, 2))

        for selection in run.selections:
            # c01's masked MSE would be 0; unmasked it is 6666.67.  It is refused as
            # incomplete instead of being scored on the two easy origins.
            self.assertEqual(selection.candidate_id, "c00")
            self.assertAlmostEqual(selection.loss, 1.0)
            self.assertIn("c01", selection.finalists)

    def test_a_mask_that_is_a_strict_subset_of_the_membership_is_incomplete(self) -> None:
        plan = SearchPlan.baseline()
        runner = PerOriginRunner({"c00": [0.0, 0.0, 0.0]}, masks={"c00": [True, True, False]})
        with self.assertRaises(ContractViolation):
            run_plan(plan, runner, configs_for(plan, 1))

    def test_two_candidates_cannot_score_different_label_arrays(self) -> None:
        plan = SearchPlan.baseline()
        runner = PerOriginRunner(
            {"c00": [0.0, 0.0, 0.0], "c01": [0.0, 0.0, 0.0]},
            labels={"c00": [0.0, 0.0, 0.0], "c01": [9.0, 9.0, 9.0]},
        )
        with self.assertRaisesRegex(ContractViolation, "shared scoring reference"):
            run_plan(plan, runner, configs_for(plan, 2))


class HeadScreenFailClosedTests(unittest.TestCase):
    """The head screen applies the same membership-only rule as the fold evaluator."""

    def record(self, mask: list[bool], labels: list[float] | None = None) -> HeadScreenRecord:
        return HeadScreenRecord(
            horizon=1,
            head_id="A4",
            fold_ids=(0,),
            predictions=(np.array([0.0, 0.0, 0.0]),),
            labels=(np.asarray(labels or [0.0, 0.0, 0.0], dtype=np.float64),),
            masks=(np.asarray(mask, dtype=bool),),
        )

    def test_a_screen_that_does_not_cover_the_membership_is_incomplete(self) -> None:
        evaluation = search._score_head_screen(  # noqa: SLF001 - the unit under test
            self.record([True, True, False]), 1, {0: (True, True, True)}, {}
        )
        self.assertFalse(evaluation.complete)
        self.assertEqual(evaluation.loss, math.inf)

    def test_a_covering_screen_is_scored_on_the_membership(self) -> None:
        evaluation = search._score_head_screen(  # noqa: SLF001 - the unit under test
            self.record([True, True, True]), 1, {0: (True, True, True)}, {}
        )
        self.assertTrue(evaluation.complete)
        self.assertAlmostEqual(evaluation.loss, 0.0)

    def test_a_screen_with_a_different_label_array_is_refused(self) -> None:
        reference: dict[tuple[int, int], np.ndarray] = {}
        search._score_head_screen(  # noqa: SLF001 - the unit under test
            self.record([True, True, True]), 1, {0: (True, True, True)}, reference
        )
        with self.assertRaisesRegex(ContractViolation, "shared scoring reference"):
            search._score_head_screen(  # noqa: SLF001 - the unit under test
                self.record([True, True, True], labels=[1.0, 1.0, 1.0]),
                1,
                {0: (True, True, True)},
                reference,
            )


class ResultKeyTest(unittest.TestCase):
    def key(self, **changes: object) -> ResultKey:
        base = {
            "policy_digest": SearchPlan.baseline().digest,
            "registry_digest": "registry-digest",
            "code_digest": "code-digest",
            "cell": Cell(3, "cpi_only"),
            "config_id": "c00",
            "seed": 0,
            "fold_id": 4,
        }
        base.update(changes)
        return ResultKey(**base)  # type: ignore[arg-type]

    def test_the_key_is_a_stable_hex_digest(self) -> None:
        canonical = self.key().canonical()
        self.assertRegex(canonical, r"\A[0-9a-f]{64}\Z")
        self.assertEqual(canonical, self.key().canonical())
        self.assertEqual(RESULT_KEY_SCHEMA, "abacus-tuning-result-key-v1")

    def test_every_fit_relevant_input_changes_the_key(self) -> None:
        base = self.key().canonical()
        variants = [
            self.key(policy_digest="other-policy"),
            self.key(registry_digest="other-registry"),
            self.key(code_digest="other-code"),
            self.key(cell=Cell(6, "cpi_only")),
            self.key(config_id="c01"),
            self.key(seed=1),
            self.key(fold_id=5),
        ]
        for variant in variants:
            self.assertNotEqual(variant.canonical(), base)

    def test_invalid_keys_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            self.key(seed=3)
        with self.assertRaises(ContractViolation):
            self.key(fold_id=40)
        with self.assertRaises(ContractViolation):
            self.key(config_id="")

    def test_the_cache_reuses_only_exact_keys(self) -> None:
        cache = ResultCache()
        runner = SyntheticRunner(config_values(1))
        cell = Cell(3, "cpi_only")
        key = self.key()
        self.assertIsNone(cache.get(key))

        cache.put(key, runner.run(cell, "c00", 0, (4,)))
        self.assertEqual(len(cache), 1)
        self.assertIsNotNone(cache.get(key))
        self.assertIsNone(cache.get(self.key(fold_id=5)))
        with self.assertRaises(ContractViolation):
            cache.put(key, runner.run(cell, "c00", 0, (4,)))


class StageSequenceTest(unittest.TestCase):
    def test_retention_rules_are_data(self) -> None:
        stages = plan_stage_sequence()
        self.assertEqual([stage.name for stage in stages], ["head_screen", "initial_profiles", "cross_block"])

        head, profiles, cross = stages
        self.assertEqual(head.retention.kind, "baseline_plus_best_other")
        self.assertEqual(head.retention.keep, 2)
        self.assertEqual(head.retention.baseline_id, "A4")
        self.assertEqual(profiles.retention.baseline_id, "N9")
        self.assertEqual(profiles.retention.keep, 2)
        self.assertEqual(cross.retention.kind, "full_cartesian")
        self.assertEqual(cross.retention.reuse_existing, 2)
        self.assertIsNone(cross.retention.baseline_id)
        for stage in stages:
            self.assertEqual(stage.to_dict()["name"], stage.name)


class CliTest(unittest.TestCase):
    def test_plan_command_prints_the_active_record_and_all_three_budgets(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = cli.main(["plan"])
        output = buffer.getvalue()

        self.assertEqual(exit_code, 0)
        self.assertIn(SearchPlan.baseline().digest, output)
        self.assertIn("readiness: ready", output)
        self.assertIn("baseline (active): 24000 fits", output)
        self.assertIn("scenario_1 (inactive): 11760 fits", output)
        self.assertIn("scenario_2 (inactive): 5880 fits", output)
        for cell in SearchPlan.baseline().cells:
            self.assertIn(cell.cell_id, output)

    def test_help_exits_without_training(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as caught:
                cli.main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn("abacus_core.tuning", buffer.getvalue())

    def test_a_command_is_required(self) -> None:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                cli.main([])
        self.assertNotEqual(caught.exception.code, 0)

    def test_the_plan_command_fits_nothing(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            cli.main(["plan"])
        # The budget is enumerated, not executed: no per-round fit evidence appears.
        self.assertNotIn("new_fits", buffer.getvalue())
        self.assertEqual(compute_fit_count(SearchPlan.baseline()), 24_000)


if __name__ == "__main__":
    unittest.main()
