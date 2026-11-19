"""Acceptance tests for the synthetic validation harness — Task 2.2.4.

Invariant 5 is a claim about estimators, so the harness is tested the way it
will be used: by running estimators through it and checking it reaches the
right verdict. The doubles are chosen so each fails a *different* clause —
a harness that only rejects the obviously-broken one is not enforcing much.

``LeadLagBHEstimator`` matters most. It is not a mock in the sense the others
are: it reads the data, computes directed lagged correlations, and applies
Benjamini-Hochberg, so it is a miniature of what Arm 1 will do. If the harness
could not pass it, the harness would be wrong rather than the estimator.

``MockEdgeEstimator`` is the instructive failure. It draws edges by hash and
never looks at ``data``, so it cannot recover a dependency that exists only in
the numbers. An Invariant 5 harness that passed it would be measuring nothing.

POOL SIZE DIFFERS FROM THE WALK-FORWARD TESTS
    These tests use ``economy.series_ids`` — ``SyntheticEconomy``'s default of
    **six** series, so 30 ordered pairs and 29 null ones. ``test_walkforward``
    uses its own four-element ``SERIES`` constant, giving 12 ordered pairs.

    The difference is deliberate, not drift. An FDR measured over 11 null pairs
    is too coarse to mean much, so the economy's own pool is used here and is
    never overridden. Nothing in this file hard-codes a series list.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import pandas as pd

from abacus_core.experiment_contracts import EdgeSet, last_label_eligible_origin
from abacus_core.timing import FoldWindow

from _mocks import MockEdgeEstimator, MockNoGraphEstimator, SyntheticEconomy
from _synthetic_validation import (
    FdrReport,
    RecoveryFailure,
    assert_fdr_controlled,
    assert_global_null_controlled,
    estimate_fdr,
    global_null_rejection_rate,
    sweep_workers,
    assert_invariant_5,
    benjamini_hochberg,
    correlation_pvalue,
    lagged_correlation,
    run_recovery_trial,
    score_edges,
    synthetic_fold,
)

FDR = 0.10
HORIZON = 6
SEEDS = [20260919 + i for i in range(16)]
NULL_SEEDS = [20260919 + i for i in range(40)]


def _edge_set(fold: FoldWindow, pairs: Sequence[tuple[str, str]], *,
              arm: str = "arm1",
              p_value: Mapping[tuple[str, str], float] | None = None) -> EdgeSet:
    return EdgeSet(
        fold=fold, edges=list(pairs), estimator="correlation", arm=arm, lag_order=6,
        estimation_start=fold.train_start,
        estimation_end=last_label_eligible_origin(fold, HORIZON),
        horizon=HORIZON,
        p_value=dict(p_value or {}),
    )


# ------------------------------------------------------------------- doubles
@dataclass
class LeadLagBHEstimator:
    """Directed lagged correlation with Benjamini-Hochberg. Reads the data.

    A miniature of Arm 1: for every ordered pair it tests whether the source's
    past predicts the target's present, takes the best lag with a Bonferroni
    correction inside the pair, then applies BH across pairs. Not a Granger
    test — no autoregressive control — but it has the property that matters
    here, which is that it is *directed* and *data-driven*.
    """

    name: str = "leadlag-bh"
    arm: str = "arm1"
    horizon: int = HORIZON
    max_lag: int = 6
    fdr: float = FDR

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        if data is None:
            raise ValueError("LeadLagBHEstimator needs data; it is not a hash draw")
        pvalues: dict[tuple[str, str], float] = {}
        for source in series_ids:
            for target in series_ids:
                if source == target:
                    continue
                best = 1.0
                for lag in range(1, self.max_lag + 1):
                    r = lagged_correlation(data[source], data[target], lag)
                    n = max(0, min(len(data[source]), len(data[target])) - lag)
                    # Bonferroni across the lags searched within this pair.
                    best = min(best, min(1.0, correlation_pvalue(r, n) * self.max_lag))
                pvalues[(source, target)] = best
        survivors = benjamini_hochberg(pvalues, self.fdr)
        return _edge_set(fold, sorted(survivors), arm=self.arm,
                         p_value={k: v for k, v in pvalues.items() if k in survivors})


@dataclass
class ReversedEstimator:
    """Finds the dependency but reports it backwards. The named failure."""

    name: str = "reversed"
    arm: str = "arm1"
    horizon: int = HORIZON

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        return _edge_set(fold, [("target", "driver")], arm=self.arm)


@dataclass
class SilentEstimator:
    """Discovers nothing. FDP is 0.0, which must not be enough to pass."""

    name: str = "silent"
    arm: str = "arm5"
    horizon: int = HORIZON

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        return _edge_set(fold, [], arm=self.arm)


@dataclass
class PromiscuousEstimator:
    """Reports every ordered pair. Recovers the true edge, drowns it."""

    name: str = "promiscuous"
    arm: str = "arm1"
    horizon: int = HORIZON

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        pairs = [(a, b) for a in series_ids for b in series_ids if a != b]
        return _edge_set(fold, pairs, arm=self.arm)


@dataclass
class TrueEdgeOnlyEstimator:
    """An oracle. Establishes the harness accepts a perfect result."""

    name: str = "oracle"
    arm: str = "arm1"
    horizon: int = HORIZON
    economy: SyntheticEconomy = field(default_factory=SyntheticEconomy)

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        return _edge_set(fold, sorted(self.economy.true_edges), arm=self.arm)


class InvariantFiveTests(unittest.TestCase):
    """The verdicts the harness must reach."""

    def setUp(self) -> None:
        self.economy = SyntheticEconomy()
        self.fold = synthetic_fold(self.economy)

    def test_a_data_driven_estimator_recovers_the_true_edge(self) -> None:
        """The case the invariant is written for."""
        report = assert_invariant_5(LeadLagBHEstimator(), self.economy, fold=self.fold)
        self.assertEqual(report.recovered, (("driver", "target"),))
        self.assertEqual(report.missed, ())
        self.assertEqual(report.reverse_found, ())
        self.assertEqual(report.power, 1.0)
        # Deliberately NOT asserting FDP <= FDR here: with one true edge a
        # single trial's FDP is 0, 1/2, 2/3, ... and this trial's is 0.50
        # because BH admits one chance edge among the noise. See
        # FdrControlTests for the claim BH actually makes.

    def test_the_true_edge_is_recovered_at_every_lead(self) -> None:
        """Everything else runs at the default lead of 3.

        An estimator hard-coded to lag 3 would pass the rest of this suite, so
        the lead is swept. The economy's ``lead_months`` is the only thing that
        changes; the estimator is not told what it is.
        """
        for lead in (1, 3, 6):
            with self.subTest(lead_months=lead):
                economy = SyntheticEconomy(lead_months=lead)
                report = assert_invariant_5(LeadLagBHEstimator(), economy)
                self.assertEqual(report.recovered, (("driver", "target"),))
                self.assertEqual(report.reverse_found, ())

    def test_an_oracle_passes(self) -> None:
        report = assert_invariant_5(TrueEdgeOnlyEstimator(), self.economy, fold=self.fold)
        self.assertEqual(report.false_discovery_proportion, 0.0)

    def test_the_reverse_direction_is_rejected(self) -> None:
        """The failure Invariant 5 names explicitly."""
        with self.assertRaises(RecoveryFailure) as caught:
            assert_invariant_5(ReversedEstimator(), self.economy, fold=self.fold)
        self.assertIn("REVERSE", str(caught.exception))
        self.assertIn("causal direction backwards", str(caught.exception))

    def test_discovering_nothing_does_not_pass(self) -> None:
        """FDP is 0.0 with no discoveries; the true-edge clause must still bite."""
        report = run_recovery_trial(SilentEstimator(), self.economy, fold=self.fold)
        self.assertEqual(report.false_discovery_proportion, 0.0)
        self.assertFalse(report.passes())
        with self.assertRaisesRegex(RecoveryFailure, "missed true edges"):
            assert_invariant_5(SilentEstimator(), self.economy, fold=self.fold)

    def test_discovering_everything_fails_on_the_reverse_edge(self) -> None:
        """Emitting every ordered pair recovers the true edge and the reverse.

        Recorded because it shows the per-trial clause is not only about the
        true edge: an estimator can have perfect recall and still fail, which
        is the point of scoring direction separately.
        """
        report = run_recovery_trial(PromiscuousEstimator(), self.economy, fold=self.fold)
        self.assertEqual(report.missed, ())
        self.assertEqual(report.reverse_found, (("target", "driver"),))
        with self.assertRaisesRegex(RecoveryFailure, "REVERSE"):
            assert_invariant_5(PromiscuousEstimator(), self.economy, fold=self.fold)

    def test_a_data_blind_estimator_can_pass_the_per_trial_clause_by_chance(self) -> None:
        """Why the per-trial clause alone is not enough.

        MockEdgeEstimator draws by hash and never reads `data`, so it cannot
        know the dependency. At density 0.5 it emits roughly half the ordered
        pairs, and `driver -> target` is among them — so it passes recovery and
        reverse-rejection without having measured anything. This is recorded
        rather than worked around: it is the reason Invariant 5 needs the
        across-trials clause as well.

        The assertion is on the false-discovery proportion, not on the edge
        count: the count is incidental to the argument and pinning it would
        give a test that fails when the hash draw changes rather than when the
        behaviour does.
        """
        report = run_recovery_trial(MockEdgeEstimator(density=0.5), self.economy,
                                    fold=self.fold)
        self.assertEqual(report.recovered, (("driver", "target"),))
        self.assertTrue(report.passes(), "the per-trial clause is passed by luck here")
        self.assertGreater(report.false_discovery_proportion, 0.9)

    def test_a_data_blind_estimator_is_caught_across_trials(self) -> None:
        """The clause that does catch it."""
        with self.assertRaisesRegex(RecoveryFailure, "mean false-discovery proportion"):
            assert_fdr_controlled(lambda: MockEdgeEstimator(density=0.5),
                                  seeds=SEEDS, fdr=FDR)

    def test_a_data_blind_estimator_gives_the_same_graph_on_every_economy(self) -> None:
        """Direct evidence of data-blindness: the economy changes, the graph does not."""
        report = estimate_fdr(lambda: MockEdgeEstimator(density=0.5), seeds=SEEDS)
        fdps = {r.false_discovery_proportion for r in report.trials}
        self.assertEqual(len(fdps), 1,
                         "a data-reading estimator would vary across economies")

    def test_the_no_graph_arm_fails_invariant_5(self) -> None:
        """Arm 5 is legal as an ablation and must still fail edge recovery."""
        with self.assertRaisesRegex(RecoveryFailure, "missed true edges"):
            assert_invariant_5(MockNoGraphEstimator(), self.economy, fold=self.fold)


class FdrControlTests(unittest.TestCase):
    """The across-trials half of Invariant 5."""

    def test_the_screen_controls_the_rate_under_the_global_null(self) -> None:
        """The sharp instrument: no true edge, so any discovery is false.

        Under the global null, FDR at q reduces to P(any rejection) <= q, a
        Bernoulli rate rather than a mean of a coarse ratio. Measured 0.100 on
        60 economies against a predicted bound of 0.10.
        """
        rate = assert_global_null_controlled(LeadLagBHEstimator, seeds=NULL_SEEDS, fdr=FDR)
        self.assertLessEqual(rate, FDR * 1.5)

    def test_a_promiscuous_screen_fails_the_global_null(self) -> None:
        """It rejects on every economy, so its stated level is meaningless."""
        with self.assertRaisesRegex(RecoveryFailure, "stated level is not honest"):
            assert_global_null_controlled(PromiscuousEstimator, seeds=NULL_SEEDS, fdr=FDR)

    def test_a_fresh_estimator_is_built_for_every_trial(self) -> None:
        """Same concern as the walk-forward loop, one level up.

        A screen that accumulated across economies would not be measuring the
        rate it reports. Nothing else here catches it: every estimator in this
        file is stateless, so reusing one is invisible.
        """
        class CountingEstimator:
            calls: ClassVar[int] = 0
            name, arm, horizon = "counting", "arm1", HORIZON

            def __init__(self) -> None:
                self.mine = 0

            def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                         data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
                type(self).calls += 1
                self.mine += 1
                # A reused instance sees mine > 1 and reports a different graph.
                pairs = ([("driver", "target")] if self.mine == 1
                         else [("driver", "target"), ("noise_0", "noise_1")])
                return _edge_set(fold, pairs)

        CountingEstimator.calls = 0
        report = estimate_fdr(CountingEstimator, seeds=SEEDS[:4])
        self.assertEqual(CountingEstimator.calls, 4)
        self.assertEqual({r.n_discoveries for r in report.trials}, {1},
                         "a reused estimator would report 2 discoveries after the first trial")

    def test_the_data_driven_screen_keeps_full_power_across_economies(self) -> None:
        report = estimate_fdr(LeadLagBHEstimator, seeds=SEEDS)
        self.assertEqual(report.mean_power, 1.0)

    def test_mean_fdp_is_within_tolerance_for_the_data_driven_screen(self) -> None:
        report = assert_fdr_controlled(LeadLagBHEstimator, seeds=SEEDS, fdr=FDR)
        self.assertLess(report.mean_fdp, 0.5,
                        "far below the data-blind screen's 0.92")


class SignalSensitivityTests(unittest.TestCase):
    """Where the screen stops seeing the edge.

    Not a pass/fail boundary — measurements, recorded because real predictors
    will carry far less signal than the default 0.8 and we should know the
    order of magnitude before that matters. Recovery rate over 24 economies at
    lead 3, by months of data, 30 pairs tested:

        months        0.8    0.6    0.5    0.4    0.3   0.25    0.2   0.15   0.1
        109 (h=6)   24/24  24/24  24/24  24/24  22/24  13/24   7/24   2/24  0/24
        240 (here)  24/24  24/24  24/24  24/24  24/24  24/24  16/24   3/24  0/24

    **The sample size a real fold gives the screen matters more than the
    signal does.** This harness generates 240 months, but PR-3.6 puts 109
    labels in a fold at h = 6. At 240 the screen is perfect down to 0.25; at
    109 it is already a coin flip there. The breakdown moves from between 0.2
    and 0.15 to between 0.3 and 0.25.

    At signal 0.30 / 0.25, across all four blueprint label counts:

        h = 1,  116 months   22/24   13/24
        h = 3,  114 months   22/24   14/24
        h = 6,  109 months   22/24   13/24
        h = 12,  97 months   19/24   12/24

    **The reverse edge was never reported — 0 of 48 at every horizon**,
    including cells where recovery was at 50%. Power degrades with signal and
    with sample size; direction discrimination does not. The screen goes quiet
    rather than going backwards, which is the failure that would matter.

    Three caveats on reading these numbers:

    1. **The 109-month rows use the 240-month fold.** A 109-month economy
       cannot build a rolling 10-year fold, and the fold supplies only the
       dates the EdgeSet declares — sample size is ``len(data)``. So these
       measure the estimator's sensitivity at 109 observations, not a true
       end-to-end 109-month fold.
    2. **0.3 is optimistic as a floor.** This is a lead-lag correlation screen
       on iid noise with one clean linear dependency. Arm 1 is Granger with an
       autoregressive control on persistent, cross-correlated macro series, and
       will be *less* powerful than this at the same signal strength.
    3. **The horizons barely separate.** 97 to 116 months is not enough spread
       to matter, so the binding constraint is the 120-month training window
       itself, not the horizon.

    The assertions below pin only the ends and the no-reverse invariant, not
    the breakdown point, which moves with sample length and pool size.
    """

    SEEDS_12 = [20260919 + i for i in range(12)]

    def _recovery_rate(self, signal: float) -> tuple[int, int]:
        recovered = reverse = 0
        for seed in self.SEEDS_12:
            economy = SyntheticEconomy(signal=signal, seed=seed)
            report = run_recovery_trial(LeadLagBHEstimator(), economy)
            recovered += bool(report.recovered)
            reverse += bool(report.reverse_found)
        return recovered, reverse

    def test_a_strong_signal_is_always_recovered(self) -> None:
        recovered, reverse = self._recovery_rate(0.8)
        self.assertEqual(recovered, len(self.SEEDS_12))
        self.assertEqual(reverse, 0)

    def test_a_moderate_signal_is_still_recovered(self) -> None:
        """0.3 is well below the default and still reliable."""
        recovered, _ = self._recovery_rate(0.3)
        self.assertEqual(recovered, len(self.SEEDS_12))

    def test_a_very_weak_signal_is_not_recovered(self) -> None:
        """Otherwise the screen would be finding an edge that is not there."""
        recovered, _ = self._recovery_rate(0.05)
        self.assertEqual(recovered, 0)

    def test_the_reverse_edge_is_never_reported_at_any_strength(self) -> None:
        """Power degrades with signal; direction discrimination does not."""
        for signal in (0.8, 0.3, 0.15, 0.05):
            with self.subTest(signal=signal):
                _, reverse = self._recovery_rate(signal)
                self.assertEqual(reverse, 0)


class ScoringTests(unittest.TestCase):
    """score_edges counts the right things."""

    def setUp(self) -> None:
        self.economy = SyntheticEconomy()
        self.fold = synthetic_fold(self.economy)

    def test_the_reverse_edge_is_not_counted_as_an_ordinary_false_positive(self) -> None:
        """It is the named failure, so it is reported separately."""
        report = score_edges(_edge_set(self.fold, [("target", "driver")]), self.economy)
        self.assertEqual(report.reverse_found, (("target", "driver"),))
        self.assertEqual(report.false_positives, ())

    def test_a_noise_edge_is_an_ordinary_false_positive(self) -> None:
        report = score_edges(_edge_set(self.fold, [("noise_0", "noise_1")]), self.economy)
        self.assertEqual(report.false_positives, (("noise_0", "noise_1"),))
        self.assertEqual(report.reverse_found, ())

    def test_fdp_divides_by_discoveries_not_by_pairs_tested(self) -> None:
        """Dividing by pairs tested would make any sparse graph look excellent."""
        report = score_edges(
            _edge_set(self.fold, [("driver", "target"), ("noise_0", "noise_1")]),
            self.economy)
        self.assertEqual(report.n_discoveries, 2)
        self.assertGreater(report.n_null_pairs, 2)
        self.assertAlmostEqual(report.false_discovery_proportion, 0.5)

    def test_null_pair_count_excludes_the_true_edge(self) -> None:
        report = score_edges(_edge_set(self.fold, []), self.economy)
        ids = self.economy.series_ids
        self.assertEqual(report.n_null_pairs, len(ids) * (len(ids) - 1) - 1)


class StatisticsTests(unittest.TestCase):
    """The pieces the estimator double is built from."""

    def setUp(self) -> None:
        self.data = SyntheticEconomy().generate()

    def test_the_lead_is_detectable_in_the_right_direction(self) -> None:
        forward = lagged_correlation(self.data["driver"], self.data["target"], 3)
        backward = lagged_correlation(self.data["target"], self.data["driver"], 3)
        self.assertGreater(abs(forward), 0.5)
        self.assertLess(abs(backward), 0.3)
        self.assertGreater(abs(forward), abs(backward))

    def test_the_lead_is_at_the_economys_stated_lag(self) -> None:
        economy = SyntheticEconomy()
        by_lag = {lag: abs(lagged_correlation(self.data["driver"], self.data["target"], lag))
                  for lag in range(1, 7)}
        self.assertEqual(max(by_lag, key=lambda k: by_lag[k]), economy.lead_months)

    def test_lag_zero_is_refused(self) -> None:
        """A zero lag is symmetric and carries no direction."""
        with self.assertRaisesRegex(ValueError, "no direction"):
            lagged_correlation(self.data["driver"], self.data["target"], 0)

    def test_bh_admits_nothing_when_no_pvalue_is_small(self) -> None:
        self.assertEqual(benjamini_hochberg({("a", "b"): 0.9, ("b", "a"): 0.8}, FDR), set())

    def test_bh_admits_a_clearly_significant_pair(self) -> None:
        survivors = benjamini_hochberg({("a", "b"): 1e-12, ("b", "a"): 0.9}, FDR)
        self.assertEqual(survivors, {("a", "b")})

    def test_bh_is_less_strict_than_bonferroni(self) -> None:
        """Otherwise BH is not doing what it is there for."""
        pvalues = {("a", f"n{i}"): 0.05 for i in range(5)}
        bonferroni = FDR / len(pvalues)           # 0.02
        self.assertTrue(all(p > bonferroni for p in pvalues.values()),
                        "fixture must sit above the Bonferroni threshold to be a test")
        self.assertEqual(len(benjamini_hochberg(pvalues, FDR)), 5)

    def test_a_correlation_of_zero_is_not_significant(self) -> None:
        self.assertGreater(correlation_pvalue(0.0, 200), 0.9)


class HarnessContractTests(unittest.TestCase):
    """The harness's own edges."""

    def test_the_synthetic_fold_spans_the_economy(self) -> None:
        economy = SyntheticEconomy()
        fold = synthetic_fold(economy)
        self.assertEqual(len(fold.month_ends), economy.n_months)

    def test_an_economy_too_short_for_a_fold_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "too short"):
            synthetic_fold(SyntheticEconomy(n_months=12))

    def test_the_report_describes_itself(self) -> None:
        economy = SyntheticEconomy()
        report = run_recovery_trial(LeadLagBHEstimator(), economy)
        self.assertIn("power", report.describe())
        self.assertIn("FDP", report.describe())

    def test_it_runs_without_an_explicit_fold(self) -> None:
        """The harness builds its own fold, so a caller needs only an estimator."""
        report = run_recovery_trial(TrueEdgeOnlyEstimator(), SyntheticEconomy())
        self.assertTrue(report.passes())


@dataclass
class SeedSensitiveEstimator:
    """Reports a different number of extra edges per economy, so trial order is observable."""

    name: str = "seed-sensitive"
    arm: str = "arm1"
    horizon: int = HORIZON

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        assert data is not None
        extra = [("noise_0", "noise_1"), ("noise_1", "noise_0"), ("noise_0", "target")]
        k = int(abs(data["target"][0]) * 1e6) % 4
        return _edge_set(fold, [("driver", "target"), *extra[:k]], arm=self.arm)


class PooledSweepTests(unittest.TestCase):
    """The heavy tier's 1,000-seed loops fan out over processes; the answer must not change."""

    POOL_SEEDS = list(range(20))

    def test_pooled_fdr_trials_equal_the_serial_ones_in_seed_order(self) -> None:
        serial = FdrReport(trials=tuple(
            run_recovery_trial(SeedSensitiveEstimator(), SyntheticEconomy(seed=s)) for s in self.POOL_SEEDS))
        pooled = estimate_fdr(SeedSensitiveEstimator, seeds=self.POOL_SEEDS, workers=2)
        self.assertGreater(len({t.n_discoveries for t in serial.trials}), 1, "order must be observable")
        self.assertEqual(len(pooled.trials), len(self.POOL_SEEDS))
        self.assertEqual(pooled.trials, serial.trials)

    def test_pooled_global_null_rate_equals_the_serial_one(self) -> None:
        serial = global_null_rejection_rate(PromiscuousEstimator, seeds=self.POOL_SEEDS, workers=1)
        pooled = global_null_rejection_rate(PromiscuousEstimator, seeds=self.POOL_SEEDS, workers=2)
        self.assertEqual(pooled, serial)
        self.assertEqual(pooled, 1.0)

    def test_the_worker_count_comes_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {"ABACUS_SWEEP_WORKERS": "3"}):
            self.assertEqual(sweep_workers(2000), 3)
            self.assertEqual(sweep_workers(2), 2, "never more workers than seeds")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ABACUS_SWEEP_WORKERS", None)
            self.assertEqual(sweep_workers(4), 1, "a short sweep stays serial")


if __name__ == "__main__":
    unittest.main()
