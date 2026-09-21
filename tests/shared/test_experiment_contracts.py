"""Offline acceptance tests for the Task 1.1.5 experiment contracts.

Every test asserts the FAILURE case raises. A contract that only passes on good
input is decoration; the value is entirely in what it refuses to construct.
"""
from __future__ import annotations

import datetime as dt
import unittest
from unittest.mock import patch

import pandas as pd

from abacus_core import timing
from abacus_core.experiment_contracts import (
    ContractViolation,
    EdgeSet,
    ExperimentRun,
    Forecast,
    assert_embargo_sufficient,
    last_label_eligible_origin,
    required_embargo_months,
)

FROZEN = Forecast.FROZEN_TARGET_OBJECT


def make_fold(
    embargo_months: int = 5,
    purge_months: int = 2,
    train_months: int = 36,
    validation_months: int = 4,
    test_months: int = 4,
    fold_id: int = 3,
) -> timing.FoldWindow:
    """A FoldWindow with an explicitly sized embargo on a month-end grid."""
    gap = purge_months + embargo_months
    total = train_months + gap + validation_months + test_months
    months = tuple(pd.date_range("2000-01-31", periods=total, freq="ME"))
    train = tuple(range(train_months))
    purge = tuple(range(train_months, train_months + purge_months))
    embargo = tuple(range(train_months + purge_months, train_months + gap))
    validation = tuple(range(train_months + gap, train_months + gap + validation_months))
    test = tuple(range(validation[-1] + 1, validation[-1] + 1 + test_months))
    policy = timing.TimingPolicy(
        validation_months=validation_months,
        test_months=test_months,
        embargo_months=embargo_months,
    )
    return timing.FoldWindow(
        train_positions=train,
        validation_positions=validation,
        test_positions=test,
        purge_positions=purge,
        embargo_positions=embargo,
        month_ends=months,
        policy_identity=policy.identity,
        fold_id=fold_id,
    )


class EmbargoRuleTests(unittest.TestCase):
    def test_required_embargo_months_follows_pr_3_5(self) -> None:
        """E = max(3, h-1) exactly. A rule returning max(3, h) rejects correct folds."""
        for horizon, expected in ((1, 3), (3, 3), (4, 3), (5, 4), (6, 5), (12, 11)):
            with self.subTest(horizon=horizon):
                self.assertEqual(required_embargo_months(horizon), expected)

    def test_exact_embargo_is_accepted(self) -> None:
        """h=6 needs 5 months, not 6: the five-month fold must construct and pass."""
        assert_embargo_sufficient(make_fold(embargo_months=5), 6)
        assert_embargo_sufficient(make_fold(embargo_months=11), 12)

    def test_longer_embargo_is_accepted(self) -> None:
        """A longer embargo costs training rows but leaks nothing."""
        assert_embargo_sufficient(make_fold(embargo_months=7), 6)

    def test_short_embargo_rejected(self) -> None:
        """The failure this rule exists to prevent: a fixed 3-month embargo at h > 4."""
        for horizon, embargo in ((6, 3), (6, 4), (12, 3), (12, 10), (5, 3)):
            with self.subTest(horizon=horizon, embargo=embargo):
                with self.assertRaisesRegex(ContractViolation, "PR-3.5"):
                    assert_embargo_sufficient(make_fold(embargo_months=embargo), horizon)

    def test_nonpositive_or_inexact_horizon_rejected(self) -> None:
        for horizon in (0, -1, 6.0, "6", True, None):
            with self.subTest(horizon=horizon):
                with self.assertRaisesRegex(ContractViolation, "horizon"):
                    assert_embargo_sufficient(make_fold(), horizon)

    def test_non_foldwindow_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "FoldWindow"):
            assert_embargo_sufficient(object(), 6)


class EdgeSetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fold = make_fold()
        self.eligible = last_label_eligible_origin(self.fold, 6)

    def test_edges_estimated_outside_training_window_rejected(self) -> None:
        """THE leakage tripwire: a graph built from data the fold could not have seen."""
        with self.assertRaisesRegex(ContractViolation, "leakage"):
            EdgeSet(self.fold, [("WTI", "CPIAUCNS")], "none", "arm1", 6,
                    self.fold.train_start, self.fold.validation_end)

    def test_estimation_starting_before_training_window_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "leakage"):
            EdgeSet(self.fold, [], "none", "arm1", 6,
                    self.fold.train_start - pd.offsets.MonthEnd(1), self.fold.train_end)

    def test_reversed_estimation_window_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "ends before it starts"):
            EdgeSet(self.fold, [], "none", "arm1", 6,
                    self.fold.train_end, self.fold.train_start)

    def test_forward_label_estimator_must_declare_horizon(self) -> None:
        """A Granger edge with no declared horizon cannot be checked, so it is refused."""
        for estimator in ("granger", "correlation"):
            with self.subTest(estimator=estimator):
                with self.assertRaisesRegex(ContractViolation, "horizon must be declared"):
                    EdgeSet(self.fold, [("WTI", "CPIAUCNS")], estimator, "arm1", 6,
                            self.fold.train_start, self.eligible)

    def test_label_window_reaching_past_train_end_rejected(self) -> None:
        """Fitting through train_end reads the forward label through train_end + h."""
        with self.assertRaisesRegex(ContractViolation, "label-eligible"):
            EdgeSet(self.fold, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                    self.fold.train_start, self.fold.train_end, horizon=6)

    def test_label_window_one_month_past_eligible_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "label-eligible"):
            EdgeSet(self.fold, [], "granger", "arm1", 6, self.fold.train_start,
                    self.eligible + pd.offsets.MonthEnd(1), horizon=6)

    def test_label_window_inside_training_accepted(self) -> None:
        edges = EdgeSet(self.fold, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                        self.fold.train_start, self.eligible, horizon=6)
        self.assertEqual(len(edges.edges), 1)
        self.assertEqual(edges.fold_id, self.fold.fold_id)

    def test_non_forward_estimator_may_omit_horizon(self) -> None:
        for estimator in ("rewired", "none"):
            with self.subTest(estimator=estimator):
                EdgeSet(self.fold, [], estimator, "arm1", 6,
                        self.fold.train_start, self.fold.train_end)

    def test_declared_horizon_binds_every_estimator(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "label-eligible"):
            EdgeSet(self.fold, [], "rewired", "arm1", 6, self.fold.train_start,
                    self.fold.train_end, horizon=6)

    def test_construction_overlap_pair_rejected(self) -> None:
        """TCU is industrial production over capacity. That edge is arithmetic."""
        with self.assertRaisesRegex(ContractViolation, "construction-overlap"):
            EdgeSet(self.fold, [("TCU", "IPB50001N")], "granger", "arm1", 6,
                    self.fold.train_start, self.eligible, horizon=6,
                    excluded_pairs=frozenset({("TCU", "IPB50001N")}))

    def test_self_edge_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "self-edge"):
            EdgeSet(self.fold, [("WTI", "WTI")], "granger", "arm1", 6,
                    self.fold.train_start, self.eligible, horizon=6)

    def test_unknown_estimator_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "Unknown estimator"):
            EdgeSet(self.fold, [], "pearson", "arm1", 6,
                    self.fold.train_start, self.fold.train_end)


class ForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fold = make_fold()
        self.origin = self.fold.test_origins[0]
        self.target = self.origin + pd.offsets.MonthEnd(6)

    def test_valid_forecast_constructs(self) -> None:
        forecast = Forecast(self.fold, self.origin, 6, self.target,
                            "stgnn", "arm1", 42, 2.3, FROZEN)
        self.assertEqual(forecast.seed, 42)
        self.assertEqual(forecast.fold_id, self.fold.fold_id)

    def test_origin_outside_this_folds_test_window_rejected(self) -> None:
        """A forecast scored in the wrong fold is not comparable to the others."""
        with self.assertRaisesRegex(ContractViolation, "test origins"):
            Forecast(self.fold, self.fold.train_end, 6,
                     self.fold.train_end + pd.offsets.MonthEnd(6),
                     "stgnn", "arm1", 42, 2.3, FROZEN)

    def test_target_date_must_equal_origin_plus_horizon(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "not origin"):
            Forecast(self.fold, self.origin, 6, self.origin + pd.offsets.MonthEnd(12),
                     "stgnn", "arm1", 42, 2.3, FROZEN)

    def test_superseded_target_object_rejected(self) -> None:
        """Stops a YoY figure being scored against a cumulative log-change forecast."""
        with self.assertRaisesRegex(ContractViolation, "pre-registered"):
            Forecast(self.fold, self.origin, 6, self.target,
                     "stgnn", "arm1", 42, 2.3, "CPIAUCSL_yoy_fraction")


class ExperimentRunTests(unittest.TestCase):
    @staticmethod
    def base_run(**overrides: object) -> ExperimentRun:
        arguments: dict[str, object] = dict(
            run_id="R1", code_commit="ea5335f", config_hash="c0", prereg_hash="p0",
            seed=1, hyperparameters={"lr": 0.001, "hidden": 16}, arm="arm1",
            timestamp=dt.datetime(2026, 9, 19, 12, 0),
        )
        arguments.update(overrides)
        return ExperimentRun(**arguments)

    def test_manifest_hash_changes_when_an_input_changes(self) -> None:
        baseline = self.base_run().manifest_hash
        for name, value in (
            ("seed", 2),
            ("config_hash", "c1"),
            ("code_commit", "deadbeef"),
            ("arm", "arm2"),
            ("hyperparameters", {"lr": 0.01, "hidden": 16}),
            ("prereg_hash", "p1"),
        ):
            with self.subTest(field=name):
                self.assertNotEqual(self.base_run(**{name: value}).manifest_hash, baseline)

    def test_manifest_hash_stable_when_nothing_changes(self) -> None:
        """'iff' cuts both ways — a rerun of the same config reproduces the hash."""
        self.assertEqual(self.base_run().manifest_hash, self.base_run().manifest_hash)
        self.assertEqual(
            self.base_run(timestamp=dt.datetime(2027, 1, 1)).manifest_hash,
            self.base_run().manifest_hash,
        )

    def test_hyperparameter_order_does_not_change_the_hash(self) -> None:
        first = self.base_run(hyperparameters={"lr": 0.001, "hidden": 16}).manifest_hash
        second = self.base_run(hyperparameters={"hidden": 16, "lr": 0.001}).manifest_hash
        self.assertEqual(first, second)

    def test_short_commit_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "git hash"):
            self.base_run(code_commit="abc")

    def test_frozen_prereg_hash_admits_only_the_matching_run(self) -> None:
        """The rule that goes live at 1.1.6: a run off the pre-registration is not a result."""
        with patch.object(ExperimentRun, "FROZEN_PREREG_HASH", "p0"):
            self.assertEqual(self.base_run(prereg_hash="p0").prereg_hash, "p0")
            with self.assertRaisesRegex(ContractViolation, "frozen pre-registration"):
                self.base_run(prereg_hash="p1")
        # Restored by the context manager: an unfrozen run accepts any hash again.
        self.assertIsNone(ExperimentRun.FROZEN_PREREG_HASH)
        self.assertEqual(self.base_run(prereg_hash="p1").prereg_hash, "p1")


if __name__ == "__main__":
    unittest.main()
