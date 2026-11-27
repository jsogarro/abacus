"""run_frozen_matrix: an out-of-sample run starts only from a verified freeze and fits exactly its settings."""
import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from abacus_core.model.run_specs import RunSpec
from abacus_core.seeding import SEEDS
from abacus_core.tuning import oos
from abacus_core.tuning.freeze import (
    OOS_ARMS, ExpectedContext, FreezeViolation, SelectedConfig, synthetic_test_freeze, write_freeze,
)
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.registry import HEAD_PROFILES, NEURAL_PROFILES


def frozen(*cells):
    return synthetic_test_freeze(cells=list(cells) or None)


def retuned(record):
    """The record with every cell moved off today's defaults (A6, N2, lambda 0.5, floor 15)."""
    def move(item):
        lam = 0.0 if item.cell.supervision == "cpi_only" else 0.5
        config = SelectedConfig(head=HEAD_PROFILES[5], neural=NEURAL_PROFILES[1], lambda_weight=lam, df_floor=15)
        return dataclasses.replace(item, selected=config, graph=dataclasses.replace(item.graph, df_floor=15))
    return dataclasses.replace(record, cells=tuple(move(item) for item in record.cells))


def matching(record, *, horizon=6, case="cpi_only", seed=0, arm="arm1", fold_id=40):
    """The RunSpec that carries exactly the frozen settings of the record's (horizon, case) cell."""
    selected = next(c.selected for c in record.cells if (c.cell.horizon, c.cell.supervision) == (horizon, case))
    return RunSpec(
        horizon=horizon, fold_id=fold_id, arm=arm, case=case, seed=seed, lam=selected.lambda_weight,
        lr=selected.neural.learning_rate, hidden=selected.neural.width, dropout=selected.neural.shared_dropout,
        epochs=selected.neural.epochs, short_lag_count=selected.head.short_lag_count,
        volatility_window=selected.head.volatility_window, df_floor=selected.df_floor)


class FreezeGateTests(unittest.TestCase):
    def test_refuses_a_freeze_that_cannot_authorise_execution(self):       # the real gate, a test-only record
        record = frozen()
        inputs_for = mock.Mock()
        with self.assertRaisesRegex(FreezeViolation, "test-only"):
            oos.run_frozen_matrix([matching(record)], inputs_for, record, ExpectedContext.approved())
        inputs_for.assert_not_called()

    def test_refuses_any_device_but_cuda(self):                            # DU-008(b): no escape hatch
        record = frozen()
        with mock.patch.object(oos, "require_frozen", side_effect=lambda r, e: r), \
                mock.patch.object(oos, "run_matrix") as run:
            for device in ("cpu", "mps", ""):
                with self.subTest(device=device), self.assertRaisesRegex(FreezeViolation, "DU-008"):
                    oos.run_frozen_matrix([matching(record)], mock.Mock(), record, "expected", device=device)
        run.assert_not_called()

    def test_the_gate_runs_before_anything_is_fitted(self):
        record = frozen()
        with mock.patch.object(oos, "require_frozen", side_effect=FreezeViolation("no")) as gate, \
                mock.patch.object(oos, "run_matrix") as run:
            with self.assertRaises(FreezeViolation):
                oos.run_frozen_matrix([matching(record)], mock.Mock(), record, ExpectedContext.approved())
        gate.assert_called_once()
        run.assert_not_called()


@mock.patch.object(oos, "require_frozen", side_effect=lambda record, expected: record)
class FrozenSettingsTests(unittest.TestCase):
    def run_specs(self, specs, record, **kw):
        with mock.patch.object(oos, "run_matrix", return_value=("fitted",)) as run:
            result = oos.run_frozen_matrix(specs, "inputs_for", record, "expected", **kw)
        return result, run

    def test_runs_specs_that_carry_the_frozen_settings(self, gate):
        record = frozen()
        specs = [matching(record, case=c, seed=s, arm=a) for c in ("cpi_only", "forecast_all")
                 for s in (0, 4) for a in ("arm1", "arm3")]
        result, run = self.run_specs(specs, record, workers=3, device="cuda")
        self.assertEqual(result, ("fitted",))
        run.assert_called_once_with(specs, "inputs_for", on_result=None, workers=3, device="cuda",
                                    freeze_digest=record.freeze_digest)
        gate.assert_called_once_with(record, "expected")

    def test_reads_every_setting_from_the_freeze_not_the_defaults(self, gate):
        record = retuned(frozen())
        specs = [matching(record, case=c) for c in ("cpi_only", "forecast_all")]
        self.assertEqual(self.run_specs(specs, record)[0], ("fitted",))
        for case in ("cpi_only", "forecast_all"):
            with self.subTest(case=case), self.assertRaisesRegex(FreezeViolation, "frozen"):
                self.run_specs([matching(frozen(), case=case)], record)

    def test_refuses_a_spec_that_differs_from_its_cell_in_any_tuned_setting(self, gate):
        record = frozen()
        base = matching(record, case="forecast_all")
        for change in (dict(lr=1e-3), dict(hidden=32), dict(dropout=0.3), dict(epochs=40), dict(lam=0.5),
                       dict(short_lag_count=6), dict(volatility_window=6), dict(df_floor=15)):
            with self.subTest(change=change):
                with self.assertRaisesRegex(FreezeViolation, "frozen"):
                    self.run_specs([matching(record), dataclasses.replace(base, **change)], record)

    def test_refuses_a_seed_outside_the_oos_set(self, gate):
        record = frozen()
        with self.assertRaisesRegex(FreezeViolation, "seed 5"):
            self.run_specs([matching(record, seed=5)], record)

    def test_refuses_a_cell_the_freeze_does_not_record(self, gate):
        record = frozen(Cell(6, "cpi_only"))
        with self.assertRaisesRegex(FreezeViolation, "h = 12"):
            self.run_specs([matching(frozen(), horizon=12)], record)

    def test_nothing_is_fitted_when_one_spec_is_refused(self, gate):
        record = frozen()
        with mock.patch.object(oos, "run_matrix") as run, self.assertRaises(FreezeViolation):
            oos.run_frozen_matrix([matching(record), matching(record, seed=9)], "inputs_for", record, "expected")
        run.assert_not_called()



class FrozenSpecTests(unittest.TestCase):
    def test_specs_carry_each_cells_frozen_settings(self):
        record = retuned(frozen())
        specs = oos.frozen_specs(record, {6: (40, 41), 12: (40,)}, cases=("cpi_only", "forecast_all"))
        self.assertEqual(len(specs), 3 * 2 * len(SEEDS))
        self.assertEqual(specs, tuple(sorted(specs)))
        for spec in specs:
            with self.subTest(spec=spec):
                self.assertEqual(spec, matching(record, horizon=spec.horizon, case=spec.case, seed=spec.seed,
                                                fold_id=spec.fold_id))
        with mock.patch.object(oos, "require_frozen"), mock.patch.object(oos, "run_matrix") as run:
            oos.run_frozen_matrix(specs, "inputs_for", record, "expected")     # they pass the gate's own check
        run.assert_called_once()

    def test_refuses_a_horizon_the_freeze_does_not_record(self):
        with self.assertRaisesRegex(FreezeViolation, "h = 12"):
            oos.frozen_specs(frozen(Cell(6, "cpi_only")), {12: (40,)}, cases=("cpi_only",))


class ArmSelectionTests(unittest.TestCase):
    FOLDS = {6: (40, 41), 12: (40,)}
    CASES = ("cpi_only", "forecast_all")

    def test_the_default_is_arm1_only(self):
        specs = oos.frozen_specs(frozen(), self.FOLDS, cases=self.CASES)
        self.assertTrue(specs)
        self.assertEqual({spec.arm for spec in specs}, {"arm1"})
        self.assertEqual(len(specs), 3 * len(self.CASES) * len(SEEDS))

    def test_control_arms_inherit_the_arm1_cell_settings(self):
        record = retuned(frozen())
        baseline = oos.frozen_specs(record, self.FOLDS, cases=self.CASES)
        controls = oos.frozen_specs(record, self.FOLDS, cases=self.CASES, arms=("arm4", "arm5"))
        self.assertEqual({spec.arm for spec in controls}, {"arm4", "arm5"})
        self.assertEqual(len(controls), 2 * len(baseline))
        by_key = {(spec.horizon, spec.case, spec.fold_id, spec.seed): spec for spec in baseline}
        for spec in controls:
            with self.subTest(spec=spec):
                self.assertEqual(spec, matching(record, horizon=spec.horizon, case=spec.case, seed=spec.seed,
                                                arm=spec.arm, fold_id=spec.fold_id))
                self.assertEqual(dataclasses.replace(spec, arm="arm1"), by_key[
                    (spec.horizon, spec.case, spec.fold_id, spec.seed)])

    def test_arm2_and_arm3_specs_differ_from_arm1_only_in_the_arm_they_name(self):
        record = retuned(frozen())
        baseline = oos.frozen_specs(record, self.FOLDS, cases=self.CASES)
        arm23 = oos.frozen_specs(record, self.FOLDS, cases=self.CASES, arms=("arm2", "arm3"))
        self.assertEqual({spec.arm for spec in arm23}, {"arm2", "arm3"})
        self.assertEqual(len(arm23), 2 * len(baseline))
        by_key = {(spec.horizon, spec.case, spec.fold_id, spec.seed): spec for spec in baseline}
        for spec in arm23:
            with self.subTest(spec=spec):
                key = (spec.horizon, spec.case, spec.fold_id, spec.seed)
                self.assertEqual(spec, dataclasses.replace(by_key[key], arm=spec.arm))
        inputs_for = mock.Mock(name="inputs_for")
        with mock.patch.object(oos, "require_frozen"), mock.patch.object(oos, "run_matrix") as run:
            oos.run_frozen_matrix(arm23, inputs_for, record, "expected")
        (passed_specs, passed_inputs), kwargs = run.call_args
        self.assertIs(passed_specs, arm23)                          # the caller's specs, not a re-derived copy
        self.assertIs(passed_inputs, inputs_for)                    # and the caller's own input builder
        self.assertEqual(kwargs, {"on_result": None, "workers": 1, "device": "cuda",
                                  "freeze_digest": record.freeze_digest})

    def test_every_oos_arm_id_is_accepted(self):
        arms = tuple(arm for arm, _ in OOS_ARMS)
        specs = oos.frozen_specs(frozen(), {6: (40,)}, cases=("cpi_only",), arms=arms)
        self.assertEqual({spec.arm for spec in specs}, set(arms))

    def test_an_unknown_arm_is_refused(self):
        for arm in ("arm6", "Arm4", ""):
            with self.subTest(arm=arm), self.assertRaisesRegex(FreezeViolation, "unknown OOS arm"):
                oos.frozen_specs(frozen(), {6: (40,)}, cases=("cpi_only",), arms=(arm,))

    def test_the_gate_accepts_control_specs_because_arm_is_not_part_of_the_lookup(self):
        record = retuned(frozen())
        specs = oos.frozen_specs(record, self.FOLDS, cases=self.CASES, arms=("arm4", "arm5"))
        with mock.patch.object(oos, "require_frozen") as gate, mock.patch.object(oos, "run_matrix") as run:
            oos.run_frozen_matrix(specs, "inputs_for", record, "expected")
        gate.assert_called_once_with(record, "expected")
        run.assert_called_once()

    def test_a_control_spec_retuned_off_its_arm1_cell_is_still_refused(self):
        record = frozen()
        specs = oos.frozen_specs(record, {6: (40,)}, cases=("cpi_only",), arms=("arm4",))
        with mock.patch.object(oos, "require_frozen"), mock.patch.object(oos, "run_matrix") as run:
            with self.assertRaisesRegex(FreezeViolation, "frozen"):
                oos.run_frozen_matrix([dataclasses.replace(specs[0], lr=1e-3)], "inputs_for", record, "expected")
        run.assert_not_called()


class LoadAuthorityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def test_loads_the_freeze_and_its_expected_context(self):
        record = frozen()
        write_freeze(record, self.root / "freeze.json")
        (self.root / "expect.json").write_text("{}")
        with mock.patch.object(oos, "require_frozen") as gate:
            loaded, expected = oos.load_authority(self.root / "freeze.json", self.root / "expect.json")
        gate.assert_called_once_with(loaded, expected)
        self.assertEqual(loaded.freeze_digest, record.freeze_digest)
        self.assertIsInstance(expected, ExpectedContext)

    def test_refuses_a_freeze_the_gate_refuses_before_anything_is_built(self):   # 6a.EXE fails before its frames
        write_freeze(frozen(), self.root / "freeze.json")
        (self.root / "expect.json").write_text("{}")
        with self.assertRaisesRegex(FreezeViolation, "test-only"):
            oos.load_authority(self.root / "freeze.json", self.root / "expect.json")

    def test_refuses_an_expectation_with_unknown_fields(self):          # the CLI's own parser, not a second one
        write_freeze(frozen(), self.root / "freeze.json")
        (self.root / "expect.json").write_text(json.dumps({"policy": {}}))
        with self.assertRaisesRegex(FreezeViolation, "unknown fields"):
            oos.load_authority(self.root / "freeze.json", self.root / "expect.json")

if __name__ == "__main__":
    unittest.main()
