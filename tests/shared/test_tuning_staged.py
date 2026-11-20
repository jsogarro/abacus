"""Staged-orchestrator tests: head screen, retention, reuse and union selection.

The defect these tests pin down is that nothing above the fold fitter read the
registered DU-007 sequence: no head screen, no shared screen across the two
supervision arms, no cross-block built from the retained sets, no reuse of the
profile-stage fits, and a winner chosen from the last round's survivors only.

The runner here is synthetic and deterministic: a configuration's loss is the
square of the constant it forecasts, so "cheaper" is unambiguous.  Nothing fits a
real model, reads data or claims a forecast result.  One staged run costs the
whole baseline budget (24,000 synthetic fits), so the tests share runs instead of
building one per assertion.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from abacus_core import timing
from abacus_core.experiment_contracts import ContractViolation, ExperimentRun
from abacus_core.tuning import cli, search
from abacus_core.tuning import bundle as bundle_module
from abacus_core.tuning.bundle import write_bundle
from abacus_core.tuning.providers import ReadinessError, SyntheticProvider
from abacus_core.tuning.protocol import (
    FIRST_TEST_FOLD_ID,
    Cell,
    SearchPlan,
    compute_fit_count,
)
from abacus_core.tuning.registry import (
    BASELINE_HEAD_ID,
    BASELINE_NEURAL_ID,
    HEAD_PROFILES,
    INITIAL_DF_FLOOR,
    registry_digest,
)
from abacus_core.tuning.search import (
    CandidateSettings,
    CandidateTrace,
    HeadScreenRecord,
    ResultRecord,
    StagedCellSelection,
    StagedSearchRun,
    decode_candidate_id,
    plan_stage_sequence,
    run_plan,
    run_staged_search,
)
from test_tuning_bundle import PROJECT_ROOT, records_for as bundle_records_for
from test_tuning_search import quarterly_geometry

#: The DU-007 recorded digests, copied from docs/DECISIONS.md.  A change here is a
#: change to the approved plan or registry, not a refactor.
BASELINE_PLAN_DIGEST = "dcea30990de94725990ede6f53f7158d7190caf77f7548c18ca038f226da6f81"
REGISTRY_DIGEST = "4fe66a32aec7efbcbb02509ffd483672ff02f3af726e6607b5c32aa87d6b063b"

#: One full-fidelity round is 40 folds x 3 seeds, so one configuration costs 120 fits.
FITS_PER_CONFIGURATION = 40 * 3

#: The arm's initial-profile count: the twelve N rows, plus the six F rows in
#: forecast-all (spec A.11.1).
PROFILES_PER_ARM = {"cpi_only": 12, "forecast_all": 18}


class StagedSyntheticRunner:
    """Deterministic stand-in for the fold fit and the decoder-zero head screen.

    A configuration whose value is ``v`` forecasts the constant ``v`` against a
    zero label, so its pooled ensemble MSE is ``v ** 2``.
    """

    def __init__(
        self,
        values: Mapping[str, float] | None = None,
        *,
        pipeline_default: float = 0.03,
        cross_default: float | None = None,
        head_values: Mapping[str, float] | None = None,
        head_default: float = 0.5,
        incomplete: frozenset[str] = frozenset(),
        head_incomplete: frozenset[str] = frozenset(),
    ) -> None:
        self.values = dict(values or {})
        self.pipeline_default = pipeline_default
        self.cross_default = pipeline_default if cross_default is None else cross_default
        self.head_values = dict(head_values or {})
        self.head_default = head_default
        self.incomplete = incomplete
        self.head_incomplete = head_incomplete
        self.fit_calls: list[tuple[str, str, int, tuple[int, ...]]] = []
        self.head_calls: list[tuple[int, str]] = []
        self._windows: dict[int, dict[int, timing.FoldWindow]] = {}

    def fold_windows(self, horizon: int) -> tuple[timing.FoldWindow, ...]:
        return quarterly_geometry(horizon)

    def _window(self, horizon: int, fold_id: int) -> timing.FoldWindow:
        cached = self._windows.get(horizon)
        if cached is None:
            cached = {item.fold_id: item for item in self.fold_windows(horizon)}
            self._windows[horizon] = cached
        return cached[fold_id]

    def _value(self, config_id: str) -> float:
        if config_id in self.values:
            return self.values[config_id]
        return self.cross_default if config_id.startswith("C-") else self.pipeline_default

    def run(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
    ) -> ResultRecord:
        self.fit_calls.append((cell.cell_id, config_id, seed, folds))
        count = len(self._window(cell.horizon, folds[0]).test_positions)
        return ResultRecord(
            cell=cell,
            config_id=config_id,
            seed=seed,
            folds=folds,
            predictions=np.full(count, self._value(config_id), dtype=np.float64),
            labels=np.zeros(count, dtype=np.float64),
            mask=np.ones(count, dtype=bool),
            complete=config_id not in self.incomplete,
        )

    def run_head_screen(self, horizon: int, head_id: str) -> HeadScreenRecord:
        self.head_calls.append((horizon, head_id))
        value = self.head_values.get(head_id, self.head_default)
        windows = [
            window
            for window in self.fold_windows(horizon)
            if window.fold_id < FIRST_TEST_FOLD_ID
        ]
        return HeadScreenRecord(
            horizon=horizon,
            head_id=head_id,
            fold_ids=tuple(window.fold_id for window in windows),
            predictions=tuple(
                np.full(len(window.test_positions), value, dtype=np.float64)
                for window in windows
            ),
            labels=tuple(
                np.zeros(len(window.test_positions), dtype=np.float64) for window in windows
            ),
            masks=tuple(np.ones(len(window.test_positions), dtype=bool) for window in windows),
            complete=head_id not in self.head_incomplete,
        )


def rows(run: StagedSearchRun, cell: Cell) -> dict[str, tuple[str, float, bool, bool]]:
    """Every trace row of one cell, keyed by candidate id."""
    return {
        row.candidate_id: (row.stage, row.loss, row.complete, row.eligible)
        for row in selection_for(run, cell).trace
    }


def selection_for(run: StagedSearchRun, cell: Cell) -> StagedCellSelection:
    """The one cell's staged selection."""
    return next(item for item in run.selections if item.cell == cell)


class StagedSearchRunTest(unittest.TestCase):
    """One shared run: the canonical sequence and its fit arithmetic."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = SearchPlan.baseline()
        cls.runner = StagedSyntheticRunner()
        cls.staged = run_staged_search(cls.plan, cls.runner)

    def test_the_plan_digest_is_unchanged_by_the_staged_path(self) -> None:
        self.assertEqual(self.plan.digest, BASELINE_PLAN_DIGEST)
        self.assertEqual(self.staged.plan_digest, BASELINE_PLAN_DIGEST)
        self.assertEqual(self.staged.registry_digest, REGISTRY_DIGEST)
        self.assertEqual(self.staged.stages, plan_stage_sequence())

    def test_a_caller_supplied_cross_block_is_refused_before_any_work(self) -> None:
        runner = StagedSyntheticRunner()
        with self.assertRaises(ContractViolation):
            run_staged_search(
                self.plan,
                runner,
                cross_block=[("A4", "N9", 15), ("A1", "N3", 20)],
            )
        self.assertEqual(runner.head_calls, [])
        self.assertEqual(runner.fit_calls, [])

    def test_the_head_screen_runs_once_per_horizon_and_is_shared_across_arms(self) -> None:
        horizons = sorted({cell.horizon for cell in self.plan.cells})
        expected = [(horizon, row.candidate_id) for horizon in horizons for row in HEAD_PROFILES]

        # Six screens per horizon, once each — not per arm and not per seed.
        self.assertEqual(sorted(self.runner.head_calls), sorted(expected))
        self.assertEqual(len(set(self.runner.head_calls)), len(expected))
        self.assertEqual(self.staged.head_screen_evaluations, len(expected))

        # Both arms of a horizon read the same screen, so the retained heads and
        # the head-screen losses are identical across the two supervision arms.
        for horizon in horizons:
            cpi_only = rows(self.staged, Cell(horizon, "cpi_only"))
            forecast_all = rows(self.staged, Cell(horizon, "forecast_all"))
            heads = {key: value for key, value in cpi_only.items() if key.startswith("H-")}
            self.assertEqual(len(heads), len(HEAD_PROFILES))
            self.assertEqual(
                heads, {key: value for key, value in forecast_all.items() if key.startswith("H-")}
            )
            self.assertEqual(
                selection_for(self.staged, Cell(horizon, "cpi_only")).retained_heads,
                selection_for(self.staged, Cell(horizon, "forecast_all")).retained_heads,
            )

    def test_the_profile_stage_evaluates_twelve_or_eighteen_profiles_per_arm(self) -> None:
        profiles = self.staged.stage_outcomes[1]
        self.assertEqual(profiles.name, "initial_profiles")
        counts = dict(profiles.new_configurations)
        for cell in self.plan.cells:
            self.assertEqual(counts[cell], PROFILES_PER_ARM[cell.supervision])
        self.assertEqual(
            profiles.new_fits,
            sum(PROFILES_PER_ARM[cell.supervision] for cell in self.plan.cells)
            * FITS_PER_CONFIGURATION,
        )

    def test_the_cross_block_reuses_two_fits_and_adds_ten_per_cell(self) -> None:
        cross = self.staged.stage_outcomes[2]
        self.assertEqual(cross.name, "cross_block")
        new_counts = dict(cross.new_configurations)
        reused_counts = dict(cross.reused_configurations)
        for cell in self.plan.cells:
            self.assertEqual(new_counts[cell], 10)
            self.assertEqual(reused_counts[cell], 2)
            self.assertEqual(
                new_counts[cell] + reused_counts[cell], self.plan.cross_block.combinations
            )
        self.assertEqual(cross.new_fits, 10 * FITS_PER_CONFIGURATION * len(self.plan.cells))

        # The two reused combinations are the A4 / floor-30 points the profile
        # stage already fitted, so no fit is ever computed under their composite id.
        refitted = [
            call
            for call in self.runner.fit_calls
            if call[1].startswith(f"C-{BASELINE_HEAD_ID}-")
            and call[1].endswith(f"-G{INITIAL_DF_FLOOR}")
        ]
        self.assertEqual(refitted, [])

    def test_every_stage_appears_in_the_cell_trace(self) -> None:
        for selection in self.staged.selections:
            stages = {row.stage for row in selection.trace}
            self.assertEqual(stages, {"head_screen", "initial_profiles", "cross_block"})
            self.assertEqual(
                len(selection.trace),
                len(HEAD_PROFILES) + PROFILES_PER_ARM[selection.cell.supervision] + 10,
            )

    def test_a_head_screen_row_is_recorded_but_never_eligible(self) -> None:
        for selection in self.staged.selections:
            head_rows = [row for row in selection.trace if row.stage == "head_screen"]
            self.assertEqual(len(head_rows), len(HEAD_PROFILES))
            for row in head_rows:
                self.assertFalse(row.eligible)
                self.assertTrue(row.complete)
            self.assertFalse(selection.candidate_id.startswith("H-"))

    def test_every_winner_decodes_to_a_complete_pipeline_configuration(self) -> None:
        for selection in self.staged.selections:
            settings = decode_candidate_id(selection.candidate_id, selection.cell.supervision)
            self.assertEqual(selection.settings, settings)
            self.assertTrue(settings.is_pipeline_configuration)
            self.assertIsNotNone(settings.neural_id)
            self.assertIn(settings.df_floor, self.plan.cross_block.df_floors)


class RetentionTest(unittest.TestCase):
    """A4 and N9 survive a screen that scores them badly."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = SearchPlan.baseline()
        cls.runner = StagedSyntheticRunner(
            {"I-N9": 50.0, "I-N3": 0.1},
            pipeline_default=5.0,
            head_values={BASELINE_HEAD_ID: 40.0},
            head_default=0.1,
        )
        cls.staged = run_staged_search(cls.plan, cls.runner)

    def test_a4_and_n9_are_force_retained_against_cheaper_competitors(self) -> None:
        for selection in self.staged.selections:
            # Every other head ties at 0.01, so the best other is the lowest id.
            self.assertEqual(selection.retained_heads, (f"H-{BASELINE_HEAD_ID}", "H-A1"))
            self.assertEqual(selection.retained_profiles[0], f"I-{BASELINE_NEURAL_ID}")
            self.assertEqual(selection.retained_profiles[1], "I-N3")

    def test_the_retained_baselines_reach_the_cross_block(self) -> None:
        for selection in self.staged.selections:
            cross_ids = {
                row.candidate_id for row in selection.trace if row.stage == "cross_block"
            }
            self.assertIn(f"C-{BASELINE_HEAD_ID}-{BASELINE_NEURAL_ID}-G15", cross_ids)
            self.assertIn("C-A1-N3-G20", cross_ids)
            # The A4 / floor-30 point is the profile stage's own fit, reused rather
            # than refitted, so it enters the union under its I- id only.
            self.assertNotIn(
                f"C-{BASELINE_HEAD_ID}-{BASELINE_NEURAL_ID}-G{INITIAL_DF_FLOOR}", cross_ids
            )
            self.assertIn(f"I-{BASELINE_NEURAL_ID}", rows(self.staged, selection.cell))


class IncompleteBaselineTest(unittest.TestCase):
    """Spec 2.5: an incomplete candidate is ineligible, and a missing baseline stops the run."""

    def test_an_incomplete_neural_baseline_raises(self) -> None:
        runner = StagedSyntheticRunner(
            {"I-N9": 50.0, "I-N3": 0.1},
            pipeline_default=5.0,
            head_values={BASELINE_HEAD_ID: 40.0},
            head_default=0.1,
            incomplete=frozenset({f"I-{BASELINE_NEURAL_ID}"}),
        )
        with self.assertRaisesRegex(ReadinessError, "retention baseline"):
            run_staged_search(SearchPlan.baseline(), runner)

    def test_an_incomplete_head_baseline_raises(self) -> None:
        runner = StagedSyntheticRunner(
            {"I-N9": 50.0, "I-N3": 0.1},
            pipeline_default=5.0,
            head_values={BASELINE_HEAD_ID: 40.0},
            head_default=0.1,
            head_incomplete=frozenset({BASELINE_HEAD_ID}),
        )
        with self.assertRaisesRegex(ReadinessError, "retention baseline"):
            run_staged_search(SearchPlan.baseline(), runner)


class UnionSelectionTest(unittest.TestCase):
    """The winner is chosen from the union, not from the last stage."""

    def test_an_initial_profile_beats_every_cross_block_candidate(self) -> None:
        plan = SearchPlan.baseline()
        runner = StagedSyntheticRunner(
            {"I-N9": 0.03, "I-N3": 0.02, "I-F15": 0.01},
            pipeline_default=0.03,
            cross_default=1.0,
            head_values={BASELINE_HEAD_ID: 100.0},
            head_default=100.0,
        )
        run = run_staged_search(plan, runner)

        for selection in run.selections:
            expected = "I-F15" if selection.cell.supervision == "forecast_all" else "I-N3"
            self.assertEqual(selection.candidate_id, expected)
            self.assertEqual(selection.settings.stage, "initial_profiles")
            self.assertEqual(selection.settings.head_id, BASELINE_HEAD_ID)
            self.assertEqual(selection.settings.df_floor, INITIAL_DF_FLOOR)
            cross_losses = [row.loss for row in selection.trace if row.stage == "cross_block"]
            self.assertEqual(len(cross_losses), 10)
            self.assertTrue(all(loss > selection.loss for loss in cross_losses))

        # The forecast-all arm keeps the retained profile's own lambda; CPI-only
        # keeps the arm's lambda 0.
        forecast_all = selection_for(run, Cell(1, "forecast_all"))
        self.assertEqual(forecast_all.settings.neural_id, "F15")
        self.assertEqual(forecast_all.settings.base_neural_id, "N9")
        self.assertEqual(forecast_all.settings.lambda_weight, 0.1)
        self.assertEqual(selection_for(run, Cell(1, "cpi_only")).settings.lambda_weight, 0.0)

    def test_a_cross_block_candidate_wins_when_it_is_the_cheapest(self) -> None:
        plan = SearchPlan.baseline()
        runner = StagedSyntheticRunner(
            {"I-N9": 0.4, "I-N3": 0.3},
            pipeline_default=0.5,
            cross_default=0.01,
            head_values={BASELINE_HEAD_ID: 0.5, "A6": 0.5},
            head_default=10.0,
        )
        run = run_staged_search(plan, runner)

        for selection in run.selections:
            settings: CandidateSettings = selection.settings
            self.assertEqual(selection.candidate_id[:2], "C-")
            self.assertEqual(settings.stage, "cross_block")
            self.assertEqual(settings.head_id, BASELINE_HEAD_ID)
            self.assertEqual(settings.neural_id, "N3")
            self.assertEqual(settings.base_neural_id, "N3")
            self.assertEqual(settings.df_floor, 15)


class DecodeTest(unittest.TestCase):
    def test_every_id_form_decodes(self) -> None:
        head = decode_candidate_id("H-A6", "cpi_only")
        self.assertEqual((head.stage, head.head_id, head.neural_id), ("head_screen", "A6", None))
        self.assertFalse(head.is_pipeline_configuration)

        initial = decode_candidate_id("I-N9", "forecast_all")
        self.assertEqual(initial.df_floor, INITIAL_DF_FLOOR)
        self.assertEqual(initial.lambda_weight, 0.2)
        self.assertEqual(initial.head_id, BASELINE_HEAD_ID)

        cross = decode_candidate_id("C-A1-F18-G20", "forecast_all")
        self.assertEqual((cross.head_id, cross.neural_id, cross.df_floor), ("A1", "F18", 20))
        self.assertEqual(cross.base_neural_id, "N10")
        self.assertEqual(cross.lambda_weight, 0.5)
        self.assertTrue(cross.is_pipeline_configuration)

    def test_unapproved_ids_and_arms_are_refused(self) -> None:
        for candidate_id in ("A4", "I-N99", "C-A9-N9-G15", "C-A4-N9-G99", "H-A4-extra", ""):
            with self.assertRaises(ContractViolation):
                decode_candidate_id(candidate_id, "cpi_only")
        with self.assertRaises(ContractViolation):
            decode_candidate_id("I-F15", "cpi_only")


class RunPlanUnchangedTest(unittest.TestCase):
    """The staged orchestrator sits above run_plan and changes nothing about it."""

    def test_the_three_budgets_and_the_plan_digest_are_unchanged(self) -> None:
        self.assertEqual(SearchPlan.baseline().digest, BASELINE_PLAN_DIGEST)
        self.assertEqual(compute_fit_count(SearchPlan.baseline()), 24_000)
        self.assertEqual(compute_fit_count(SearchPlan.scenario_1()), 11_760)
        self.assertEqual(compute_fit_count(SearchPlan.scenario_2()), 5_880)
        self.assertEqual(registry_digest(), REGISTRY_DIGEST)

    def test_run_plan_still_selects_from_its_own_round_and_never_screens(self) -> None:
        plan = SearchPlan.baseline()
        runner = StagedSyntheticRunner({"c00": 0.0, "c01": 1.0, "c02": 2.0})
        configs: dict[Cell, Sequence[str]] = {
            cell: ("c00", "c01", "c02") for cell in plan.cells
        }
        run = run_plan(plan, runner, configs)

        self.assertEqual(run.plan_digest, BASELINE_PLAN_DIGEST)
        self.assertEqual(runner.head_calls, [])
        self.assertEqual(run.rounds[0].new_fits, 3 * FITS_PER_CONFIGURATION * len(plan.cells))
        for selection in run.selections:
            self.assertEqual(selection.candidate_id, "c00")
            self.assertEqual(selection.finalists, ("c00", "c01", "c02"))


class RunValidationCommandTest(unittest.TestCase):
    def test_run_validation_requires_the_bundle_the_device_and_an_output(self) -> None:
        for argv in (
            ["run-validation"],
            ["run-validation", "--inputs", "bundle"],
            ["run-validation", "--inputs", "bundle", "--device", "cpu"],
            ["run-validation", "--inputs", "bundle", "--output", "out.json"],
        ):
            with self.subTest(argv=argv):
                with mock.patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        cli.main(argv)
                self.assertEqual(raised.exception.code, 2)

    def test_run_validation_refuses_an_unusable_bundle_and_fits_nothing(self) -> None:
        buffer = io.StringIO()
        with mock.patch.object(
            search,
            "run_staged_search",
            side_effect=AssertionError("run_staged_search must not be called"),
        ):
            with redirect_stdout(buffer):
                exit_code = cli.main(
                    [
                        "run-validation",
                        "--inputs",
                        str(Path(tempfile.gettempdir()) / "no-such-bundle"),
                        "--device",
                        "cpu",
                        "--output",
                        str(Path(tempfile.gettempdir()) / "never-written.json"),
                    ]
                )

        self.assertEqual(exit_code, 1)
        self.assertIn("the input bundle is unusable", buffer.getvalue())

    def test_run_validation_records_the_device_and_the_selection(self) -> None:
        inputs = SyntheticProvider(periods=60, train_months=36, horizons=(1,)).canonical_inputs
        records = bundle_records_for(inputs)
        cell = Cell(horizon=1, supervision="cpi_only")
        settings = CandidateSettings(
            candidate_id="A4",
            stage="initial_profiles",
            head_id="A4",
            neural_id="N9",
            base_neural_id=None,
            lambda_weight=0.0,
            df_floor=30,
        )
        trace = CandidateTrace(
            candidate_id="A4", stage="initial_profiles", loss=0.5, complete=True, eligible=True
        )
        run = StagedSearchRun(
            plan_digest=SearchPlan.baseline().digest,
            registry_digest="0" * 64,
            stages=(),
            head_screen_evaluations=0,
            stage_outcomes=(),
            selections=(
                StagedCellSelection(
                    cell=cell,
                    candidate_id="A4",
                    settings=settings,
                    loss=0.5,
                    retained_heads=("A4",),
                    retained_profiles=("N9",),
                    trace=(trace,),
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "selection.json"
            bundle_path = Path(directory) / "bundle"
            write_bundle(
                inputs,
                records,
                bundle_path,
                code_commit="0" * 40,
                project_root=PROJECT_ROOT,
            )
            buffer = io.StringIO()
            with mock.patch.object(search, "run_staged_search", return_value=run):
                with redirect_stdout(buffer):
                    exit_code = cli.main(
                        [
                            "run-validation",
                            "--inputs",
                            str(bundle_path),
                            "--device",
                            "cpu",
                            "--output",
                            str(out),
                        ]
                    )

            self.assertEqual(exit_code, 0)
            document = json.loads(out.read_text(encoding="utf-8"))
            receipt = Path(str(out) + ".sha256").read_text(encoding="ascii")
            self.assertEqual(
                receipt,
                hashlib.sha256(out.read_bytes()).hexdigest() + "  " + document["started_at_utc"] + "\n",
            )

        self.assertEqual(document["device"], "cpu")
        self.assertEqual(document["selections"][0]["candidate_id"], "A4")
        self.assertEqual(document["selections"][0]["head_id"], "A4")
        self.assertEqual(document["selections"][0]["df_floor"], 30)
        self.assertEqual(document["selections"][0]["trace"][0]["candidate_id"], "A4")
        self.assertIn("selections:", buffer.getvalue())
        # DU-008 / Amendment 4: a CPU run says so, and the document records it.
        self.assertIn("is not the registered CUDA path", buffer.getvalue())
        self.assertFalse(document["registered_device"])

    def test_run_validation_refuses_an_edited_pre_registration(self) -> None:
        """Recording the hash is not pinning it: an edited file must stop the run."""
        inputs = SyntheticProvider(periods=60, train_months=36, horizons=(1,)).canonical_inputs
        records = bundle_records_for(inputs)
        with tempfile.TemporaryDirectory() as directory:
            bundle_path = Path(directory) / "bundle"
            write_bundle(
                inputs,
                records,
                bundle_path,
                code_commit="0" * 40,
                project_root=PROJECT_ROOT,
            )
            buffer = io.StringIO()
            with mock.patch.object(ExperimentRun, "FROZEN_PREREG_HASH", "0" * 64):
                with mock.patch.object(
                    search,
                    "run_staged_search",
                    side_effect=AssertionError("run_staged_search must not be called"),
                ):
                    with redirect_stdout(buffer):
                        exit_code = cli.main(
                            [
                                "run-validation",
                                "--inputs",
                                str(bundle_path),
                                "--device",
                                "cpu",
                                "--output",
                                str(Path(directory) / "never-written.json"),
                            ]
                        )

        self.assertEqual(exit_code, 1)
        self.assertIn("is not the frozen pre-registration", buffer.getvalue())

    def test_run_validation_refuses_a_bundle_from_another_tree(self) -> None:
        """The bundle names the tree it was built from; a different tree must not run it."""
        inputs = SyntheticProvider(periods=60, train_months=36, horizons=(1,)).canonical_inputs
        records = bundle_records_for(inputs)
        with tempfile.TemporaryDirectory() as directory:
            bundle_path = Path(directory) / "bundle"
            write_bundle(
                inputs,
                records,
                bundle_path,
                code_commit="0" * 40,
                project_root=PROJECT_ROOT,
            )
            buffer = io.StringIO()
            with mock.patch.object(bundle_module, "code_digest", return_value="f" * 64):
                with mock.patch.object(
                    search,
                    "run_staged_search",
                    side_effect=AssertionError("run_staged_search must not be called"),
                ):
                    with redirect_stdout(buffer):
                        exit_code = cli.main(
                            [
                                "run-validation",
                                "--inputs",
                                str(bundle_path),
                                "--device",
                                "cpu",
                                "--output",
                                str(Path(directory) / "never-written.json"),
                            ]
                        )

        self.assertEqual(exit_code, 1)
        self.assertIn("was built from another tree", buffer.getvalue())

    def test_the_other_commands_still_work(self) -> None:
        for argv in (["plan"], ["registry"]):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                exit_code = cli.main(argv)
            self.assertEqual(exit_code, 0)
            self.assertTrue(buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
