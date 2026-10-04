"""Acceptance tests for the dry-run walk-forward loop — Task 2.2.2.

The state-leak tests are the reason this task exists, so they carry the most
weight here. Each uses a double that leaks in a *different* way, because a
check that only catches the one leak it was written against is decoration:

* ``LeakyClassStateForecaster`` accumulates on a class attribute — what a
  cached normalisation statistic or a memoised scaler looks like in plain
  Python. A per-fold factory does not reset it.
* ``LeakyTorchStyleForecaster`` exposes ``state_dict()`` and mutates it — the
  shape of real weights and real optimiser momentum buffers, without a torch
  dependency.
* ``reuse_factory`` hands back the *same* instance every fold, which is the
  mistake a caller makes rather than one a component makes.

The doubles live here rather than in ``_mocks.py`` because that file is under
review in #12; adding to it would invalidate the review in progress.
"""
from __future__ import annotations

import dataclasses
import unittest
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar

import pandas as pd

from abacus_core.experiment_contracts import EdgeSet, Forecast
from abacus_core.timing import FoldWindow
from test_experiment_contracts import BLUEPRINT_LABELS, blueprint_folds

from _mocks import (
    MockConstantForecaster,
    MockEdgeEstimator,
    MockNoGraphEstimator,
    MockSTGNN,
    SyntheticEconomy,
    observed,
)
from _walkforward import (
    StateLeak,
    WalkForwardRun,
    derive_seed,
    run_walk_forward,
    state_fingerprint,
)

SERIES = ["target", "driver", "noise_0", "noise_1"]
HORIZON = 6


def fold_data(folds: Sequence[FoldWindow]) -> dict[str, list[float]]:
    """Values laid out positionally against the shared month grid."""
    economy = SyntheticEconomy(n_series=len(SERIES), n_months=len(folds[0].month_ends))
    return economy.generate()


# --------------------------------------------------------------- leaky doubles
class LeakyClassStateForecaster:
    """Leak one: accumulates on the CLASS, so a fresh instance still sees it.

    This is the shape of a cached normalisation statistic — the thing a factory
    cannot protect against, and the reason the loop fingerprints rather than
    only rebuilding.
    """

    seen_origins: ClassVar[list[str]] = []

    name = "leaky-class-state"
    arm = "leaky"
    horizon = HORIZON

    @property
    def hyperparameters(self) -> Mapping[str, object]:
        return {}

    def fit_predict(self, fold: FoldWindow, origin: pd.Timestamp, edges: EdgeSet | None,
                    data: Mapping[str, Sequence[float]], seed: int = 0) -> Forecast:
        type(self).seen_origins.append(str(pd.Timestamp(origin).date()))
        history = observed(fold, data["target"], origin)
        value = (history[-1] if history else 0.0) + 0.001 * len(type(self).seen_origins)
        return Forecast(fold, origin, self.horizon,
                        pd.Timestamp(origin) + pd.offsets.MonthEnd(self.horizon),
                        self.name, self.arm, seed, value, Forecast.FROZEN_TARGET_OBJECT)


class LeakyTorchStyleForecaster:
    """Leak two: carries a ``state_dict``, the torch convention, and mutates it.

    Stands in for nn.Module weights and Optimizer momentum buffers without
    importing torch. The instance is rebuilt per fold, so this only leaks when
    the caller reuses it — which ``reuse_factory`` does.
    """

    name = "leaky-torch-style"
    arm = "leaky"
    horizon = HORIZON

    def __init__(self) -> None:
        self._weights: dict[str, float] = {"w": 0.0, "momentum": 0.0}

    def state_dict(self) -> Mapping[str, object]:
        return dict(self._weights)

    @property
    def hyperparameters(self) -> Mapping[str, object]:
        return {}

    def fit_predict(self, fold: FoldWindow, origin: pd.Timestamp, edges: EdgeSet | None,
                    data: Mapping[str, Sequence[float]], seed: int = 0) -> Forecast:
        self._weights["w"] += 0.5          # a step of "training"
        self._weights["momentum"] = 0.9 * self._weights["momentum"] + 0.5
        history = observed(fold, data["target"], origin)
        return Forecast(fold, origin, self.horizon,
                        pd.Timestamp(origin) + pd.offsets.MonthEnd(self.horizon),
                        self.name, self.arm, seed,
                        (history[-1] if history else 0.0) + self._weights["w"],
                        Forecast.FROZEN_TARGET_OBJECT)


class LeakyClassStateEstimator:
    """The estimator-side counterpart of LeakyClassStateForecaster.

    Every other leaky double here is a forecaster, so the estimator half of the
    loop's check tuple was unexercised: deleting it left all 25 tests green.
    An edge estimator is at least as exposed as a model — a Granger screen that
    memoises lag selections, a BH threshold cached across folds, or a warm
    covariance estimate all survive a fresh instance the same way.
    """

    seen_folds: ClassVar[list[int]] = []

    name = "leaky-class-state-estimator"
    arm = "leaky"

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        type(self).seen_folds.append(fold.fold_id)
        # The accumulated state even changes the graph, as a real cache would.
        width = 1 + len(type(self).seen_folds) % 2
        return MockEdgeEstimator(density=0.3 * width).estimate(fold, series_ids, data)


def reuse_factory(instance: object) -> Callable[[], object]:
    """A factory that hands back the same object every time — the caller's mistake."""
    return lambda: instance


class StateLeakTests(unittest.TestCase):
    """No fitted state survives between folds."""

    def setUp(self) -> None:
        LeakyClassStateForecaster.seen_origins = []
        LeakyClassStateEstimator.seen_folds = []
        self.folds = blueprint_folds(HORIZON)[:3]
        self.data = fold_data(self.folds)

    def test_class_level_accumulation_is_caught(self) -> None:
        """A cached statistic above the instance survives a factory; the loop must see it."""
        with self.assertRaises(StateLeak) as caught:
            run_walk_forward(
                self.folds, SERIES, self.data,
                estimator_factory=MockEdgeEstimator,
                forecaster_factory=LeakyClassStateForecaster,
            )
        self.assertIn("fold 1", str(caught.exception))
        self.assertIn("accumulating above the instance", str(caught.exception))

    def test_reused_instance_carrying_weights_is_caught(self) -> None:
        """The torch shape: same object across folds, state_dict moved by fitting."""
        shared = LeakyTorchStyleForecaster()
        with self.assertRaises(StateLeak):
            run_walk_forward(
                self.folds, SERIES, self.data,
                estimator_factory=MockEdgeEstimator,
                forecaster_factory=reuse_factory(shared),  # type: ignore[arg-type]
            )

    def test_class_level_accumulation_in_the_ESTIMATOR_is_caught(self) -> None:
        """The estimator half of the check tuple, which nothing else exercises.

        Deleting ("estimator", estimator, baseline_estimator) from the loop left
        all 25 other tests passing, so the estimator branch was unverified. An
        edge estimator carrying state across folds is the same leak as a model
        carrying weights: it has seen k folds of data by the time it estimates
        fold k+1.
        """
        with self.assertRaises(StateLeak) as caught:
            run_walk_forward(
                self.folds, SERIES, self.data,
                estimator_factory=LeakyClassStateEstimator,
                forecaster_factory=lambda: MockSTGNN(horizon=HORIZON),
            )
        message = str(caught.exception)
        self.assertIn("fold 1", message)
        self.assertIn("estimator", message)
        self.assertIn("LeakyClassStateEstimator", message)

    def test_a_clean_forecaster_completes(self) -> None:
        """The check is not simply refusing everything."""
        run = run_walk_forward(
            self.folds, SERIES, self.data,
            estimator_factory=MockEdgeEstimator,
            forecaster_factory=lambda: MockSTGNN(horizon=HORIZON),
        )
        self.assertEqual(len(run.results), len(self.folds))

    def test_the_two_leaks_are_distinct_failures(self) -> None:
        """Rebuilding defeats the torch-style leak; only fingerprinting defeats the class one."""
        run = run_walk_forward(
            self.folds, SERIES, self.data,
            estimator_factory=MockEdgeEstimator,
            forecaster_factory=LeakyTorchStyleForecaster,  # rebuilt per fold: legal
        )
        self.assertEqual(len(run.results), len(self.folds))
        with self.assertRaises(StateLeak):
            run_walk_forward(
                self.folds, SERIES, self.data,
                estimator_factory=MockEdgeEstimator,
                forecaster_factory=LeakyClassStateForecaster,
            )

    def test_the_check_would_see_a_component_that_mutated(self) -> None:
        """Non-vacuity: the torch-style double really does move under fitting."""
        run = run_walk_forward(
            self.folds, SERIES, self.data,
            estimator_factory=MockEdgeEstimator,
            forecaster_factory=LeakyTorchStyleForecaster,
        )
        self.assertTrue(all(r.mutated for r in run.results),
                        "fingerprint did not move during a fold, so equality proves nothing")


class FingerprintTests(unittest.TestCase):
    """state_fingerprint is written against interfaces, not against one mock."""

    def test_state_dict_changes_move_the_fingerprint(self) -> None:
        component = LeakyTorchStyleForecaster()
        before = state_fingerprint(component)
        component._weights["w"] += 1.0
        self.assertNotEqual(before, state_fingerprint(component))

    def test_class_level_mutation_moves_the_fingerprint_of_a_fresh_instance(self) -> None:
        LeakyClassStateForecaster.seen_origins = []
        before = state_fingerprint(LeakyClassStateForecaster())
        LeakyClassStateForecaster.seen_origins.append("2001-01-31")
        self.assertNotEqual(before, state_fingerprint(LeakyClassStateForecaster()))
        LeakyClassStateForecaster.seen_origins = []

    def test_state_dict_is_read_even_when_it_is_not_in_the_instance_dict(self) -> None:
        """The torch case: a slotted component whose weights __dict__ cannot see.

        Without this, the state_dict layer of the fingerprint is dead code — the
        other double keeps its weights in the instance dict, so the instance
        layer alone catches it.
        """
        class Slotted:
            __slots__ = ("_hidden",)

            def __init__(self) -> None:
                self._hidden = 0.0

            def state_dict(self) -> Mapping[str, object]:
                return {"w": self._hidden}

        component = Slotted()
        before = state_fingerprint(component)
        component._hidden = 1.0
        self.assertNotEqual(before, state_fingerprint(component),
                            "state_dict changes must move the fingerprint")

    def test_an_explicit_hook_is_preferred(self) -> None:
        class Hooked:
            def state_fingerprint(self) -> str:
                return "pinned"
        self.assertEqual(state_fingerprint(Hooked()), "pinned")

    def test_two_fresh_clean_instances_fingerprint_alike(self) -> None:
        self.assertEqual(state_fingerprint(MockSTGNN()), state_fingerprint(MockSTGNN()))


class ForecastMembershipTests(unittest.TestCase):
    """Every forecast belongs to its own fold, and there is one per test origin."""

    def setUp(self) -> None:
        self.folds = blueprint_folds(HORIZON)[:4]
        self.data = fold_data(self.folds)
        self.run = run_walk_forward(
            self.folds, SERIES, self.data,
            estimator_factory=MockEdgeEstimator,
            forecaster_factory=lambda: MockSTGNN(horizon=HORIZON, graph_sensitivity=0.3),
        )

    def test_every_forecast_origin_is_in_its_own_folds_test_block(self) -> None:
        for result, fold in zip(self.run.results, self.folds):
            own = {pd.Timestamp(o) for o in fold.test_origins}
            for forecast in result.forecasts:
                self.assertIn(pd.Timestamp(forecast.origin), own)
                self.assertEqual(forecast.fold.fold_id, fold.fold_id)

    def test_no_forecast_lands_in_another_folds_test_block(self) -> None:
        """Stronger than the above: origins must not stray across fold boundaries."""
        for index, result in enumerate(self.run.results):
            others: set[pd.Timestamp] = set()
            for other_index, fold in enumerate(self.folds):
                if other_index != index:
                    others |= {pd.Timestamp(o) for o in fold.test_origins}
            own = {pd.Timestamp(o) for o in self.folds[index].test_origins}
            for forecast in result.forecasts:
                self.assertNotIn(pd.Timestamp(forecast.origin), others - own)

    def test_forecast_count_matches_the_folds_test_origin_count(self) -> None:
        for result, fold in zip(self.run.results, self.folds):
            self.assertEqual(len(result.forecasts), len(fold.test_origins))

    def test_total_count_matches_the_sum_over_folds(self) -> None:
        expected = sum(len(f.test_origins) for f in self.folds)
        self.assertEqual(len(self.run.forecasts), expected)

    def test_every_origin_is_covered_exactly_once(self) -> None:
        for result, fold in zip(self.run.results, self.folds):
            produced = [pd.Timestamp(f.origin) for f in result.forecasts]
            self.assertEqual(sorted(produced), sorted(pd.Timestamp(o) for o in fold.test_origins))
            self.assertEqual(len(produced), len(set(produced)))

    def test_it_runs_at_every_blueprint_horizon(self) -> None:
        for horizon in BLUEPRINT_LABELS:
            with self.subTest(horizon=horizon):
                folds = blueprint_folds(horizon)[:2]
                run = run_walk_forward(
                    folds, SERIES, fold_data(folds),
                    estimator_factory=lambda h=horizon: MockEdgeEstimator(horizon=h),
                    forecaster_factory=lambda h=horizon: MockSTGNN(horizon=h),
                )
                self.assertEqual(len(run.forecasts),
                                 sum(len(f.test_origins) for f in folds))


class DeterminismTests(unittest.TestCase):
    """Same seed, same numbers — Invariant 6."""

    def setUp(self) -> None:
        self.folds = blueprint_folds(HORIZON)[:3]
        self.data = fold_data(self.folds)

    def _run(self, seed: int) -> WalkForwardRun:
        return run_walk_forward(
            self.folds, SERIES, self.data,
            estimator_factory=MockEdgeEstimator,
            forecaster_factory=lambda: MockSTGNN(horizon=HORIZON, graph_sensitivity=0.4, noise=0.1),
            seed=seed,
        )

    def test_two_runs_with_the_same_seed_are_bit_identical(self) -> None:
        first, second = self._run(11), self._run(11)
        self.assertEqual(first.digest(), second.digest())
        for a, b in zip(first.forecasts, second.forecasts):
            self.assertEqual(repr(a.value), repr(b.value))

    def test_a_different_seed_changes_the_result(self) -> None:
        """Otherwise the equality above would hold for a loop that ignores the seed."""
        self.assertNotEqual(self._run(11).digest(), self._run(12).digest())

    def test_the_digest_changes_when_only_a_forecast_value_changes(self) -> None:
        """Two runs identical in every label but one number must not digest alike."""
        run = self._run(11)
        first = run.results[0]
        moved = dataclasses.replace(first.forecasts[0],
                                    value=first.forecasts[0].value + 1.0)
        perturbed = WalkForwardRun(results=(
            dataclasses.replace(first, forecasts=(moved,) + first.forecasts[1:]),
        ) + run.results[1:])
        self.assertNotEqual(run.digest(), perturbed.digest())

    def test_the_per_origin_seed_varies_within_a_fold(self) -> None:
        """A single seed reused at every origin would hide an origin-ordering bug."""
        fold = self.folds[0]
        seeds = {derive_seed(11, fold.fold_id, o) for o in fold.test_origins}
        self.assertEqual(len(seeds), len(fold.test_origins))

    def test_the_per_origin_seed_varies_across_folds(self) -> None:
        same_origin = self.folds[0].test_origins[0]
        self.assertNotEqual(derive_seed(11, 0, same_origin), derive_seed(11, 1, same_origin))


class LoopContractTests(unittest.TestCase):
    """The loop's own edges."""

    def test_an_empty_fold_sequence_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            run_walk_forward([], SERIES, {},
                             estimator_factory=MockEdgeEstimator,
                             forecaster_factory=MockSTGNN)

    def test_the_no_graph_arm_runs(self) -> None:
        """Arm 5 hands the forecaster None-shaped edges; the loop must not care."""
        folds = blueprint_folds(HORIZON)[:2]
        run = run_walk_forward(
            folds, SERIES, fold_data(folds),
            estimator_factory=MockNoGraphEstimator,
            forecaster_factory=lambda: MockSTGNN(horizon=HORIZON),
        )
        self.assertEqual(len(run.forecasts), sum(len(f.test_origins) for f in folds))
        self.assertTrue(all(len(r.edges.edges) == 0 for r in run.results))

    def test_the_graph_reaches_the_forecaster(self) -> None:
        """The loop must pass the EdgeSet through, not drop it.

        At MockEdgeEstimator's default density most folds draw an empty graph —
        0, 1, 0 and 2 edges on the first four — so `graph_term` is zero almost
        everywhere and a loop that handed `None` to the forecaster instead of the
        estimated EdgeSet would satisfy every other test in this file. This runs
        at a density that produces edges on every fold and requires the result to
        differ from the Arm 5 run.

        The non-emptiness assertion is not decoration: if the fixture ever
        degenerates to empty graphs, the comparison below becomes vacuous and
        this test would pass while proving nothing.
        """
        folds = blueprint_folds(HORIZON)[:4]
        data = fold_data(folds)

        with_graph = run_walk_forward(
            folds, SERIES, data,
            estimator_factory=lambda: MockEdgeEstimator(density=0.7),
            forecaster_factory=lambda: MockSTGNN(horizon=HORIZON, graph_sensitivity=0.9),
        )
        for result in with_graph.results:
            self.assertGreater(len(result.edges.edges), 0,
                               "fixture degenerated: an empty graph makes this test vacuous")

        no_graph = run_walk_forward(
            folds, SERIES, data,
            estimator_factory=MockNoGraphEstimator,
            forecaster_factory=lambda: MockSTGNN(horizon=HORIZON, graph_sensitivity=0.9),
        )
        self.assertEqual(len(with_graph.forecasts), len(no_graph.forecasts))
        self.assertNotEqual(with_graph.digest(), no_graph.digest())
        # Every fold's graph is non-empty, so every fold's forecasts must move.
        for graphed, ungraphed in zip(with_graph.results, no_graph.results):
            self.assertNotEqual(
                [f.value for f in graphed.forecasts],
                [f.value for f in ungraphed.forecasts],
                f"fold {graphed.fold_id} produced identical forecasts with and "
                f"without a {len(graphed.edges.edges)}-edge graph",
            )

    def test_edges_are_estimated_once_per_fold(self) -> None:
        folds = blueprint_folds(HORIZON)[:3]
        run = run_walk_forward(
            folds, SERIES, fold_data(folds),
            estimator_factory=MockEdgeEstimator,
            forecaster_factory=lambda: MockConstantForecaster(horizon=HORIZON),
        )
        self.assertEqual(len(run.results), len(folds))
        for result, fold in zip(run.results, folds):
            self.assertEqual(result.edges.fold.fold_id, fold.fold_id)


if __name__ == "__main__":
    unittest.main()
