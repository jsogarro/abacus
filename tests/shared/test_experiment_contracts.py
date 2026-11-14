"""Offline acceptance tests for the Task 1.1.5 experiment contracts.

Every test asserts the FAILURE case raises. A contract that only passes on good
input is decoration; the value is entirely in what it refuses to construct.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from abacus_core import timing
from abacus_core.experiment_contracts import (
    ContractViolation,
    EdgeSet,
    ExperimentRun,
    Forecast,
    assert_embargo_sufficient,
    assert_purge_matches_horizon,
    last_label_eligible_origin,
    required_embargo_months,
)

FROZEN = Forecast.FROZEN_TARGET_OBJECT

#: PR-3.6 labels per fold at h = 1 / 3 / 6 / 12, from the 120-month window with
#: the purge (h) and embargo (max(3, h-1)) carved out of that same span.
BLUEPRINT_LABELS = {1: 116, 3: 114, 6: 109, 12: 97}


def blueprint_folds(horizon: int) -> tuple[timing.FoldWindow, ...]:
    """Real folds from the fold builder at the blueprint's per-horizon config.

    PR-3.1 window, PR-3.3 quarterly re-estimation, PR-3.4 purge, PR-3.5 embargo,
    PR-3.8 no in-fold validation block, over the study period of PR-3.2.
    """
    months = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
    policy = timing.TimingPolicy(
        mode="rolling",
        rolling_window_years=10,
        validation_months=0,
        test_months=3,
        embargo_months=max(3, horizon - 1),
        purge_months=horizon,
        rolling_status="verified",
    )
    return timing.build_monthly_folds(months, policy, n_folds=None, min_train_months=1)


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


class PurgeRuleTests(unittest.TestCase):
    def test_purge_shorter_than_horizon_rejected(self) -> None:
        """A fold purged for the wrong h is well-formed and still wrong."""
        for horizon in (3, 6, 12):
            with self.subTest(horizon=horizon):
                with self.assertRaisesRegex(ContractViolation, "PR-3.4"):
                    assert_purge_matches_horizon(make_fold(purge_months=2), horizon)

    def test_purge_longer_than_horizon_rejected(self) -> None:
        """Unlike the embargo, a longer purge is not merely wasteful: it drops
        training rows PR-3.6's label counts assume are present."""
        with self.assertRaisesRegex(ContractViolation, "PR-3.4"):
            assert_purge_matches_horizon(make_fold(purge_months=8), 6)

    def test_purge_equal_to_horizon_accepted(self) -> None:
        assert_purge_matches_horizon(make_fold(purge_months=6, embargo_months=5), 6)

    def test_non_foldwindow_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "FoldWindow"):
            assert_purge_matches_horizon(object(), 6)


class BlueprintFoldTests(unittest.TestCase):
    """Real folds from build_monthly_folds, not hand-built fixtures.

    The double-purge defect passed every hand-built test because those fixtures
    were self-consistent. These assert against the geometry the pipeline emits.
    """

    def test_folds_carry_pr_3_6_label_counts(self) -> None:
        for horizon, expected in BLUEPRINT_LABELS.items():
            with self.subTest(horizon=horizon):
                folds = blueprint_folds(horizon)
                self.assertEqual(len(folds), 104)
                self.assertEqual(len(folds[0].train_positions), expected)
                self.assertEqual(folds[0].test_start, pd.Timestamp("2000-01-31"))
                self.assertEqual(len(folds[0].validation_positions), 0)

    def test_usable_origins_are_not_purged_twice(self) -> None:
        """The regression: the purge already sits inside the window, so every
        training month is label-eligible and train_end is the last origin."""
        for horizon, expected in BLUEPRINT_LABELS.items():
            with self.subTest(horizon=horizon):
                fold = blueprint_folds(horizon)[0]
                eligible = last_label_eligible_origin(fold, horizon)
                self.assertEqual(eligible, fold.train_end)
                usable = [
                    position for position in fold.train_positions
                    if fold.month_ends[position] <= eligible
                ]
                self.assertEqual(len(usable), expected)

    def test_edges_over_the_full_training_window_accepted(self) -> None:
        """The estimation window the blueprint prescribes must not be refused."""
        for horizon in BLUEPRINT_LABELS:
            with self.subTest(horizon=horizon):
                fold = blueprint_folds(horizon)[0]
                edges = EdgeSet(fold, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                                fold.train_start, fold.train_end, horizon=horizon)
                self.assertEqual(edges.fold_id, fold.fold_id)

    def test_folds_satisfy_the_embargo_and_purge_rules(self) -> None:
        for horizon in BLUEPRINT_LABELS:
            with self.subTest(horizon=horizon):
                fold = blueprint_folds(horizon)[0]
                assert_embargo_sufficient(fold, horizon)
                assert_purge_matches_horizon(fold, horizon)

    def test_estimating_into_the_purge_block_still_rejected(self) -> None:
        """The bound moved; it did not disappear. One month past train_end is
        the first purged month, and edges may not reach it."""
        fold = blueprint_folds(6)[0]
        with self.assertRaisesRegex(ContractViolation, "leakage"):
            EdgeSet(fold, [], "granger", "arm1", 6, fold.train_start,
                    fold.train_end + pd.offsets.MonthEnd(1), horizon=6)

    def test_hand_built_fold_without_a_covering_purge_keeps_the_subtraction(self) -> None:
        """A fold whose purge does not cover h has not had the room removed."""
        fold = make_fold(purge_months=2, embargo_months=5)
        self.assertEqual(
            last_label_eligible_origin(fold, 6),
            fold.train_end + pd.offsets.MonthEnd(-6),
        )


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

    def test_reversed_construction_overlap_pair_rejected(self) -> None:
        """The 1.1.4 list is stored in lexical order; Granger runs both directions."""
        with self.assertRaisesRegex(ContractViolation, "construction-overlap"):
            EdgeSet(self.fold, [("TCU", "IPB50001N")], "granger", "arm1", 6,
                    self.fold.train_start, self.eligible, horizon=6,
                    excluded_pairs=frozenset({("IPB50001N", "TCU")}))

    def test_both_directions_rejected_from_either_stored_order(self) -> None:
        for stored in (("TCU", "IPB50001N"), ("IPB50001N", "TCU")):
            for edge in (("TCU", "IPB50001N"), ("IPB50001N", "TCU")):
                with self.subTest(stored=stored, edge=edge):
                    with self.assertRaisesRegex(ContractViolation, "construction-overlap"):
                        EdgeSet(self.fold, [edge], "granger", "arm1", 6,
                                self.fold.train_start, self.eligible, horizon=6,
                                excluded_pairs=frozenset({stored}))

    def test_unrelated_pair_still_admitted(self) -> None:
        """Undirected matching must not start excluding edges it was not given."""
        edges = EdgeSet(self.fold, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                        self.fold.train_start, self.eligible, horizon=6,
                        excluded_pairs=frozenset({("IPB50001N", "TCU")}))
        self.assertEqual(len(edges.edges), 1)

    def test_mutating_the_caller_s_edge_list_cannot_change_the_edge_set(self) -> None:
        """frozen=True stops rebinding, not mutation of the list behind the field."""
        supplied = [("WTI", "CPIAUCNS")]
        edges = EdgeSet(self.fold, supplied, "granger", "arm1", 6,
                        self.fold.train_start, self.eligible, horizon=6)
        supplied.append(("WTI", "WTI"))
        self.assertEqual(len(edges.edges), 1)
        self.assertNotIn(("WTI", "WTI"), edges.edges)

    def test_mutating_the_caller_s_statistic_dicts_cannot_change_the_edge_set(self) -> None:
        statistic = {("WTI", "CPIAUCNS"): 4.2}
        edges = EdgeSet(self.fold, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                        self.fold.train_start, self.eligible, horizon=6,
                        statistic=statistic)
        statistic[("WTI", "CPIAUCNS")] = 99.0
        statistic[("GS10", "CPIAUCNS")] = 1.0
        self.assertEqual(dict(edges.statistic), {("WTI", "CPIAUCNS"): 4.2})

    def test_normalized_timestamps_are_written_back(self) -> None:
        """A tz-aware bound must not survive on the object it was validated for."""
        aware_start = self.fold.train_start.tz_localize("UTC")
        edges = EdgeSet(self.fold, [], "granger", "arm1", 6,
                        aware_start, self.eligible, horizon=6)
        self.assertIsNone(edges.estimation_start.tzinfo)
        self.assertEqual(edges.estimation_start, self.fold.train_start)

    def test_malformed_edge_entries_rejected(self) -> None:
        for bad in ([("WTI",)], [("WTI", "CPIAUCNS", "GS10")], ["WTI"], [(1, 2)]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ContractViolation, "pairs"):
                    EdgeSet(self.fold, bad, "none", "arm1", 6,
                            self.fold.train_start, self.fold.train_end)


class MalformedInputTests(unittest.TestCase):
    """Type guards on the values EdgeSet accepts.

    Each is reachable and enforced in source, and none had a test before the
    2.2.3 coverage audit: disabling any of them left the whole suite green.
    They are lower risk than the seed guard, since a caller has to pass
    something structurally wrong rather than merely forget an argument, but
    they are cheap and they are what stops a malformed value reaching the
    digest.
    """

    def setUp(self) -> None:
        self.fold = make_fold()

    def _edge_set(self, edges: object) -> EdgeSet:
        return EdgeSet(
            fold=self.fold, edges=edges, estimator="granger",  # type: ignore[arg-type]
            arm="arm1", lag_order=6,
            estimation_start=self.fold.train_start,
            estimation_end=self.fold.train_end,
        )

    def test_a_string_is_not_a_sequence_of_pairs(self) -> None:
        """A string is a Sequence, so the guard has to exclude it explicitly."""
        with self.assertRaisesRegex(ContractViolation, "sequence of"):
            self._edge_set("driver,target")

    def test_a_non_sequence_is_rejected(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "sequence of"):
            self._edge_set(42)

    def test_a_string_entry_is_not_a_pair(self) -> None:
        """['ab'] would otherwise unpack as ('a', 'b') — a silent wrong graph."""
        with self.assertRaisesRegex(ContractViolation, "entries must be"):
            self._edge_set(["ab"])

    def test_an_unparseable_timestamp_is_rejected(self) -> None:
        """A value pandas cannot read at all, as opposed to one it reads as NaT."""
        with self.assertRaisesRegex(ContractViolation, "not a date"):
            EdgeSet(fold=self.fold, edges=[], estimator="granger", arm="arm1",
                    lag_order=6, estimation_start=object(),  # type: ignore[arg-type]
                    estimation_end=self.fold.train_end)

    def test_not_a_time_is_rejected(self) -> None:
        """pd.Timestamp(NaT) succeeds and returns NaT, so this is a distinct branch."""
        with self.assertRaisesRegex(ContractViolation, "not a date"):
            EdgeSet(fold=self.fold, edges=[], estimator="granger", arm="arm1",
                    lag_order=6,
                    estimation_start=pd.NaT,  # type: ignore[arg-type]
                    estimation_end=self.fold.train_end)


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

    def test_an_unseeded_forecast_is_rejected(self) -> None:
        """seed=None is what a caller forgetting to thread the seed through looks like.

        Not a type guard: every other field here would be wrong by
        construction, but a missing seed is wrong by omission, and it is the
        one that Invariant 6 rests on. A forecast whose seed was never recorded
        cannot be reproduced on a fresh machine, and nothing downstream would
        notice — the number is still a number.
        """
        with self.assertRaisesRegex(ContractViolation, "unseeded"):
            Forecast(self.fold, self.origin, 6, self.target,
                     "stgnn", "arm1", None, 2.3, FROZEN)   # type: ignore[arg-type]

    def test_seed_zero_is_accepted(self) -> None:
        """Zero is a legitimate seed; the guard must test for None, not falsiness."""
        forecast = Forecast(self.fold, self.origin, 6, self.target,
                            "stgnn", "arm1", 0, 2.3, FROZEN)
        self.assertEqual(forecast.seed, 0)

    def test_superseded_target_object_rejected(self) -> None:
        """Stops a YoY figure being scored against a cumulative log-change forecast."""
        with self.assertRaisesRegex(ContractViolation, "pre-registered"):
            Forecast(self.fold, self.origin, 6, self.target,
                     "stgnn", "arm1", 42, 2.3, "CPIAUCSL_yoy_fraction")


#: Identity inputs in their pinned shapes: a full git object name and two
#: SHA-256 digests.
COMMIT = "ea5335f16352aeb4b129715d58cc1dff7666ec98"
CONFIG_HASH = "c0" * 32
#: The live lock, so a fixture run is admissible. PR-19.7 refuses any other digest
#: once the pre-registration is frozen; `"ab" * 32` is the shape to fall back to if
#: the lock is ever cleared.
PREREG_HASH = ExperimentRun.FROZEN_PREREG_HASH or "ab" * 32


class ExperimentRunTests(unittest.TestCase):
    @staticmethod
    def base_run(**overrides: object) -> ExperimentRun:
        arguments: dict[str, object] = dict(
            run_id="R1", code_commit=COMMIT, config_hash=CONFIG_HASH,
            prereg_hash=PREREG_HASH,
            seed=1, hyperparameters={"lr": 0.001, "hidden": 16}, arm="arm1",
            timestamp=dt.datetime(2026, 9, 19, 12, 0),
        )
        arguments.update(overrides)
        return ExperimentRun(**arguments)

    def test_manifest_hash_changes_when_an_input_changes(self) -> None:
        baseline = self.base_run().manifest_hash
        for name, value in (
            ("seed", 2),
            ("config_hash", "c1" * 32),
            ("code_commit", "9" + COMMIT[1:]),
            ("arm", "arm2"),
            ("hyperparameters", {"lr": 0.01, "hidden": 16}),
        ):
            with self.subTest(field=name):
                self.assertNotEqual(self.base_run(**{name: value}).manifest_hash, baseline)
        # prereg_hash is an identity input like the rest, but the live lock refuses any
        # digest but the frozen one, so the only way to vary it is with the lock cleared.
        with self.subTest(field="prereg_hash"), patch.object(
            ExperimentRun, "FROZEN_PREREG_HASH", None
        ):
            self.assertNotEqual(self.base_run(prereg_hash="cd" * 32).manifest_hash, baseline)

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

    def test_abbreviated_or_malformed_commit_rejected(self) -> None:
        """The same commit at two abbreviation lengths would be two runs."""
        for commit in (
            "ea5335f",                    # the abbreviation this file used to accept
            COMMIT[:12],
            COMMIT[:39],
            COMMIT + "0",
            COMMIT.upper(),
            "g" + COMMIT[1:],             # not hex
            "",
            42,
        ):
            with self.subTest(commit=repr(commit)):
                with self.assertRaisesRegex(ContractViolation, "git hash"):
                    self.base_run(code_commit=commit)

    def test_full_commit_accepted(self) -> None:
        self.assertEqual(self.base_run(code_commit=COMMIT).code_commit, COMMIT)

    def test_config_and_prereg_hashes_must_be_sha256_digests(self) -> None:
        for name in ("config_hash", "prereg_hash"):
            for value in ("c0", CONFIG_HASH[:63], CONFIG_HASH + "0",
                          CONFIG_HASH.upper(), "z" * 64, "", None):
                with self.subTest(field=name, value=repr(value)):
                    with self.assertRaisesRegex(ContractViolation, "SHA-256 digest"):
                        self.base_run(**{name: value})

    def test_delimiter_in_a_field_is_rejected_before_it_can_collide(self) -> None:
        """Jamal's collision: 'c0' + 'p1|xtra' digested the same as 'c0|p1' + 'xtra'.

        Canonical JSON separates fields structurally, so the collision is gone
        on its own; pinning the digest shape means such a value cannot reach the
        payload at all. Both inputs are now refused at construction.
        """
        for config_hash, prereg_hash in ((CONFIG_HASH, "p1|xtra"), ("c0|p1", PREREG_HASH)):
            with self.subTest(config_hash=config_hash, prereg_hash=prereg_hash):
                with self.assertRaisesRegex(ContractViolation, "SHA-256 digest"):
                    self.base_run(config_hash=config_hash, prereg_hash=prereg_hash)

    def test_arm_carrying_a_delimiter_stays_its_own_field(self) -> None:
        """`arm` is free text, so it is where a delimiter can still appear."""
        first = self.base_run(arm="arm1|" + PREREG_HASH).manifest_hash
        second = self.base_run(arm="arm1").manifest_hash
        self.assertNotEqual(first, second)
        self.assertEqual(self.base_run(arm="arm1|" + PREREG_HASH).manifest_hash, first)

    def test_nested_hyperparameter_order_does_not_change_the_hash(self) -> None:
        """sorted() ordered only the top level; repr kept nested insertion order."""
        first = self.base_run(
            hyperparameters={"model": {"hidden": 16, "dropout": 0.1}, "lr": 0.001}
        ).manifest_hash
        second = self.base_run(
            hyperparameters={"lr": 0.001, "model": {"dropout": 0.1, "hidden": 16}}
        ).manifest_hash
        self.assertEqual(first, second)

    def test_equal_numbers_of_different_types_hash_the_same(self) -> None:
        """16, 16.0 and a numpy int out of pandas are the same hyperparameter."""
        baseline = self.base_run(hyperparameters={"hidden": 16}).manifest_hash
        for value in (16.0, np.int64(16), np.float64(16.0)):
            with self.subTest(value=repr(value)):
                self.assertEqual(
                    self.base_run(hyperparameters={"hidden": value}).manifest_hash, baseline
                )
        self.assertNotEqual(
            self.base_run(hyperparameters={"hidden": 16.5}).manifest_hash, baseline
        )

    def test_nested_values_still_move_the_hash(self) -> None:
        """Canonicalizing must not flatten away a real difference."""
        first = self.base_run(hyperparameters={"model": {"hidden": 16}}).manifest_hash
        second = self.base_run(hyperparameters={"model": {"hidden": 32}}).manifest_hash
        self.assertNotEqual(first, second)

    def test_mutating_the_caller_s_hyperparameters_cannot_move_the_hash(self) -> None:
        supplied: dict[str, object] = {"lr": 0.001, "model": {"hidden": 16}}
        run = self.base_run(hyperparameters=supplied)
        baseline = run.manifest_hash
        supplied["lr"] = 0.01
        nested = supplied["model"]
        assert isinstance(nested, dict)
        nested["hidden"] = 32
        self.assertEqual(run.manifest_hash, baseline)

    def test_nonfinite_and_non_json_hyperparameters_rejected(self) -> None:
        for value in (float("nan"), float("inf"), object(), {1: "int key"}):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ContractViolation):
                    self.base_run(hyperparameters={"bad": value})

    def test_manifest_hash_is_a_sha256_digest(self) -> None:
        digest = self.base_run().manifest_hash
        self.assertEqual(len(digest), 64)
        self.assertTrue(all(character in "0123456789abcdef" for character in digest))

    def test_frozen_prereg_hash_admits_only_the_matching_run(self) -> None:
        """Live since v1.3 was receipted: a run off the pre-registration is not a result."""
        other = "cd" * 32
        self.assertEqual(ExperimentRun.FROZEN_PREREG_HASH, PREREG_HASH)
        self.assertEqual(self.base_run(prereg_hash=PREREG_HASH).prereg_hash, PREREG_HASH)
        with self.assertRaisesRegex(ContractViolation, "frozen pre-registration"):
            self.base_run(prereg_hash=other)
        # The guard reads the class attribute rather than a literal, so clearing it admits
        # any digest again. That is what the fixtures above fall back to.
        with patch.object(ExperimentRun, "FROZEN_PREREG_HASH", None):
            self.assertEqual(self.base_run(prereg_hash=other).prereg_hash, other)

    def test_the_lock_carries_the_digest_the_freeze_ledger_records_for_v1_3(self) -> None:
        """The lock and the ledger must not drift. The ledger is the authority."""
        ledger = Path(__file__).resolve().parents[2] / "docs" / "preregistration.FROZEN.md"
        self.assertTrue(ledger.is_file(), f"the freeze ledger is missing at {ledger}")
        text = ledger.read_text(encoding="utf-8")
        self.assertIn("## v1.3", text, "the ledger carries no v1.3 entry")
        recorded = re.search(
            r"\|\s*SHA-256\s*\|\s*`([0-9a-f]{64})`\s*\|", text.split("## v1.3", 1)[1]
        )
        self.assertIsNotNone(recorded)
        assert recorded is not None
        self.assertEqual(ExperimentRun.FROZEN_PREREG_HASH, recorded.group(1))

    def test_the_lock_fingerprints_the_preregistration_file_as_it_sits_on_disk(self) -> None:
        """The pin and the ledger agreeing says nothing about the file they describe.

        Every other check here reads the pin or the ledger's v1.3 row, never the
        bytes the pin fingerprints. Jamal reported on #201 that appending one
        byte to ``docs/preregistration.md`` left this module and
        ``test_run_manifest`` green, while changing one hex digit of the pin was
        caught. The comparison is over raw bytes on purpose, and the
        ``docs/preregistration*.md -text`` rule in ``.gitattributes`` keeps it
        meaningful by stopping git from converting the file's line endings.
        """
        prereg = Path(__file__).resolve().parents[2] / "docs" / "preregistration.md"
        self.assertTrue(prereg.is_file(), f"the pre-registration is missing at {prereg}")
        self.assertEqual(
            hashlib.sha256(prereg.read_bytes()).hexdigest(),
            ExperimentRun.FROZEN_PREREG_HASH,
            "docs/preregistration.md no longer hashes to the v1.3 lock; v1.3 is frozen, "
            "so a changed file is the finding, never a re-pinned hash",
        )


if __name__ == "__main__":
    unittest.main()
