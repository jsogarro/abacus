"""Acceptance tests for the walk-forward test doubles — Task 2.2.1.

Each double exists to prove something about the harness that will drive it, so each
test names that something. The two leak doubles are the exception to the "assert the
failure case" rule only in form: their failure case is the whole point, and both must
raise ContractViolation rather than quietly producing a graph.

Folds come from build_monthly_folds at the blueprint's per-horizon configuration,
reusing the helper the contract suite already has, so the doubles are exercised
against the geometry the pipeline emits rather than a fixture built to suit them.
"""
from __future__ import annotations

import hashlib
import json
import math
import unittest

import pandas as pd

from abacus_core import timing
from abacus_core.experiment_contracts import ContractViolation, Forecast
from test_experiment_contracts import BLUEPRINT_LABELS, blueprint_folds

from _mocks import (
    MockConstantForecaster,
    MockEdgeEstimator,
    MockLabelWindowLeakEstimator,
    MockNoGraphEstimator,
    MockRandomWalkForecaster,
    MockSTGNN,
    MockTestBlockLeakEstimator,
    SyntheticEconomy,
    mock_run_manifest,
    observed,
)

SERIES = ["target", "driver", "noise_0", "noise_1"]


def unpurged_folds(horizon: int = 6) -> tuple[timing.FoldWindow, ...]:
    """Folds from a policy that declares no purge at all.

    The blueprint carries the purge inside the window, so train_end is already
    label-safe there. This geometry is what makes the second leak visible.
    """
    months = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
    policy = timing.TimingPolicy(
        mode="rolling", rolling_window_years=10, validation_months=0, test_months=12,
        embargo_months=max(3, horizon - 1), purge_months=0, rolling_status="verified",
    )
    return timing.build_monthly_folds(months, policy, n_folds=None, min_train_months=1)


def series_data(fold: timing.FoldWindow) -> dict[str, list[float]]:
    """Synthetic values laid out positionally against this fold's month grid."""
    economy = SyntheticEconomy(n_series=len(SERIES), n_months=len(fold.month_ends))
    return economy.generate()


class ObservationWindowTests(unittest.TestCase):
    def test_observed_stops_at_the_origin(self) -> None:
        """The one place a date becomes a slice: nothing after the origin is visible."""
        fold = blueprint_folds(6)[0]
        values = list(range(len(fold.month_ends)))
        origin = fold.test_origins[0]
        history = observed(fold, [float(value) for value in values], origin)
        self.assertEqual(len(history), list(fold.month_ends).index(origin) + 1)
        self.assertEqual(history[-1], float(list(fold.month_ends).index(origin)))


    def test_a_short_series_that_still_covers_the_origin_is_accepted(self) -> None:
        """A series starting late is legitimate; only failing to reach the origin is not."""
        fold = blueprint_folds(6)[0]
        origin = fold.test_origins[0]
        required = sum(1 for end in fold.month_ends if end <= pd.Timestamp(origin))
        values = [1.0] * required          # exactly reaches the origin, shorter than the grid
        self.assertLess(len(values), len(fold.month_ends))
        self.assertEqual(len(observed(fold, values, origin)), required)

    def test_values_that_stop_before_the_origin_are_refused(self) -> None:
        """Otherwise a stale last observation is returned with no signal."""
        fold = blueprint_folds(6)[0]
        origin = fold.test_origins[0]
        required = sum(1 for end in fold.month_ends if end <= pd.Timestamp(origin))
        with self.assertRaisesRegex(ValueError, "stops before the origin"):
            observed(fold, [1.0] * (required - 1), origin)

    def test_a_ten_element_series_against_a_432_month_grid_is_refused(self) -> None:
        """The case from review: 10 values, 432-month grid, previously silent."""
        fold = blueprint_folds(6)[0]
        self.assertEqual(len(fold.month_ends), 432)
        with self.assertRaises(ValueError):
            observed(fold, [1.0] * 10, fold.test_origins[0])

    def test_empty_values_are_refused(self) -> None:
        fold = blueprint_folds(6)[0]
        with self.assertRaisesRegex(ValueError, "at least one value"):
            observed(fold, [], fold.test_origins[0])

    def test_an_origin_before_the_series_starts_is_refused(self) -> None:
        """Distinct from stopping short: nothing in the grid is at or before the origin."""
        fold = blueprint_folds(6)[0]
        early = fold.month_ends[0] - pd.offsets.MonthEnd(1)
        with self.assertRaisesRegex(ValueError, "does not reach this origin"):
            observed(fold, [1.0] * 10, early)


class RandomWalkTests(unittest.TestCase):
    """Invariant 1: this double IS the MASE denominator and must score 1.000."""

    def test_predicts_the_last_observed_value(self) -> None:
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        forecast = MockRandomWalkForecaster().fit_predict(fold, origin, None, data)
        self.assertEqual(forecast.value, observed(fold, data["target"], origin)[-1])

    def test_scored_against_itself_the_ratio_is_one_by_construction(self) -> None:
        """This proves the double IS the last-observation benchmark, nothing more.

        Both sides of the ratio reduce to `observed(...)[-1]`, so the two lists
        hold identical numbers and the ratio is 1.0 by construction rather than
        by measurement. It would still hold if the MASE denominator were defined
        over the wrong window or at the wrong step length. It does not exercise
        in-sample normalisation at all: out-of-sample random-walk MAE need not
        equal training-window MAE. Measured 2026-11-06 on fold 0 at h = 6 under
        Amendment 3's quarterly geometry: out-of-sample MAE 0.249775 over the
        fold's 3 test origins against a matched-horizon training-window MAE of
        0.285455, a ratio of 0.875006. That is a reading, not an assertion. The
        0.878970 this docstring carried before Amendment 3 is the same
        measurement under the 12-month test block, and is what
        `docs/preregistration.FROZEN.md` records; that ledger row stays as the
        annual-geometry record.

        The underlying spec conflict, Invariant 1 asserting exactly 1.000
        against PR-15.1's in-sample-per-fold denominator, is settled by
        Amendment 3 item 12, which rewrote PR-19.1 onto quantities the code
        controls: (a) the scorer returns 1.000 to floating-point tolerance when
        the matched-horizon walk is scored over the fold's own training window,
        (b) a synthetic out-of-sample average of 1.000 within a tolerance fixed
        by simulation, (c) the real-data out-of-sample ratio reported and not
        asserted. Amendment 2's 0.8 to 1.3 band is superseded and must not be
        asserted anywhere. (a) and (b) belong to Task 6b.1.1's MASE scorer; (b)
        does not exist yet.
        """
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        forecaster = MockRandomWalkForecaster()
        errors, naive = [], []
        for origin in fold.test_origins:
            forecast = forecaster.fit_predict(fold, origin, None, data)
            position = list(fold.month_ends).index(pd.Timestamp(forecast.target_date))
            actual = data["target"][position]
            errors.append(abs(actual - forecast.value))
            naive.append(abs(actual - observed(fold, data["target"], origin)[-1]))
        self.assertEqual(sum(errors) / sum(naive), 1.0)

    def test_forecast_is_a_valid_contract_object(self) -> None:
        fold = blueprint_folds(6)[0]
        forecast = MockRandomWalkForecaster().fit_predict(
            fold, fold.test_origins[0], None, series_data(fold))
        self.assertEqual(forecast.target_object, Forecast.FROZEN_TARGET_OBJECT)
        self.assertEqual(forecast.fold_id, fold.fold_id)


class ConstantForecasterTests(unittest.TestCase):
    """A plausible-looking wrong answer a working harness must reject."""

    def test_predicts_the_same_number_everywhere(self) -> None:
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        forecaster = MockConstantForecaster()
        values = {forecaster.fit_predict(fold, origin, None, data).value
                  for origin in fold.test_origins}
        self.assertEqual(values, {2.0})

    def test_is_distinguishable_from_the_random_walk(self) -> None:
        """If a harness cannot separate these two it cannot score anything."""
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        constant = MockConstantForecaster().fit_predict(fold, origin, None, data)
        walk = MockRandomWalkForecaster().fit_predict(fold, origin, None, data)
        self.assertNotEqual(constant.value, walk.value)


class NoGraphEstimatorTests(unittest.TestCase):
    """Arm 5: an empty graph is a legal graph, not an error."""

    def test_returns_an_empty_graph_that_constructs(self) -> None:
        fold = blueprint_folds(6)[0]
        edges = MockNoGraphEstimator().estimate(fold, SERIES)
        self.assertEqual(len(edges.edges), 0)
        self.assertEqual(edges.estimator, "none")
        self.assertEqual(edges.arm, "arm5")

    def test_needs_no_horizon(self) -> None:
        """`none` has no forward dependent variable, so it declares no horizon."""
        fold = blueprint_folds(6)[0]
        self.assertIsNone(MockNoGraphEstimator().estimate(fold, SERIES).horizon)


class EdgeEstimatorTests(unittest.TestCase):
    def test_estimates_within_the_label_eligible_window(self) -> None:
        for horizon in BLUEPRINT_LABELS:
            with self.subTest(horizon=horizon):
                fold = blueprint_folds(horizon)[0]
                edges = MockEdgeEstimator(horizon=horizon).estimate(fold, SERIES)
                self.assertEqual(edges.estimation_start, fold.train_start)
                self.assertEqual(edges.estimation_end, fold.train_end)

    def test_density_controls_the_graph_size(self) -> None:
        fold = blueprint_folds(6)[0]
        empty = MockEdgeEstimator(density=0.0).estimate(fold, SERIES)
        dense = MockEdgeEstimator(density=1.0).estimate(fold, SERIES)
        self.assertEqual(len(empty.edges), 0)
        self.assertEqual(len(dense.edges), len(SERIES) * (len(SERIES) - 1))

    def test_excluded_pairs_never_appear_in_either_direction(self) -> None:
        fold = blueprint_folds(6)[0]
        edges = MockEdgeEstimator(density=1.0, excluded_pairs=frozenset({("driver", "target")}))
        produced = edges.estimate(fold, SERIES).edges
        self.assertNotIn(("driver", "target"), produced)
        self.assertNotIn(("target", "driver"), produced)

    def test_is_deterministic_across_instances(self) -> None:
        """Invariant 6: same inputs, same graph, in a fresh process."""
        fold = blueprint_folds(6)[0]
        first = MockEdgeEstimator().estimate(fold, SERIES).edges
        second = MockEdgeEstimator().estimate(fold, SERIES).edges
        self.assertEqual(first, second)
        self.assertEqual(
            MockEdgeEstimator().estimate(blueprint_folds(6)[1], SERIES).edges,
            MockEdgeEstimator().estimate(blueprint_folds(6)[1], SERIES).edges,
        )


class LeakTests(unittest.TestCase):
    """Two distinct leaks, two distinct doubles, both must raise."""

    def test_estimating_into_the_test_block_raises(self) -> None:
        for horizon in BLUEPRINT_LABELS:
            with self.subTest(horizon=horizon):
                fold = blueprint_folds(horizon)[0]
                # "leakage" alone cannot tell the two bounds apart: both messages
                # end with it, and this double trips both. Match the training-window
                # wording so the test fails if that specific check is disarmed.
                with self.assertRaisesRegex(
                    ContractViolation, "not inside the training window"
                ):
                    MockTestBlockLeakEstimator().estimate(fold, SERIES)

    def test_label_window_running_past_the_training_block_raises(self) -> None:
        fold = unpurged_folds(6)[0]
        with self.assertRaisesRegex(ContractViolation, "label-eligible"):
            MockLabelWindowLeakEstimator(horizon=6).estimate(fold, SERIES)

    def test_the_two_leaks_are_distinct_failures(self) -> None:
        """The second is legal on a blueprint fold; only the first is unconditional."""
        blueprint = blueprint_folds(6)[0]
        MockLabelWindowLeakEstimator(horizon=6).estimate(blueprint, SERIES)
        with self.assertRaisesRegex(
            ContractViolation, "not inside the training window"
        ):
            MockTestBlockLeakEstimator().estimate(blueprint, SERIES)


class GraphSensitivityTests(unittest.TestCase):
    """The known null and the known signal the ablation machinery needs."""

    #: One Arm 1 graph and a degree-preserving rewiring of it: same edge count,
    #: same in- and out-degree per node, different edge set. This is the Arm 1 vs
    #: Arm 4 comparison, pinned as a fixture rather than generated, because a hash
    #: cannot be guaranteed to separate every possible rewiring.
    ARM1_EDGES = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]
    ARM4_EDGES = [("a", "c"), ("c", "b"), ("b", "d"), ("d", "a")]

    def _graphs(self, fold: timing.FoldWindow) -> list[object]:
        """Arm 5, Arm 1, a denser Arm 1, and no graph at all.

        The third entry is NOT labelled arm3: Arm 3 is density-matched to Arm 1 by
        definition, so a density=1.0 graph cannot stand for it. Labelling it arm3
        would read as Arm 3 coverage that this list does not provide — the
        matched-density case is covered by test_a_rewiring_moves_the_prediction.
        """
        return [
            MockNoGraphEstimator().estimate(fold, SERIES),
            MockEdgeEstimator(density=0.5, arm="arm1").estimate(fold, SERIES),
            MockEdgeEstimator(density=1.0, arm="arm1").estimate(fold, SERIES),
            None,
        ]

    def _pinned(self, fold: timing.FoldWindow, pairs: list[tuple[str, str]],
                arm: str) -> object:
        """An EdgeSet carrying exactly ``pairs``, bypassing the density draw."""
        from abacus_core.experiment_contracts import EdgeSet
        from abacus_core.experiment_contracts import last_label_eligible_origin
        return EdgeSet(
            fold=fold, edges=pairs, estimator="granger", arm=arm, lag_order=6,
            estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, 6),
            horizon=6,
        )

    def test_a_rewiring_moves_the_prediction(self) -> None:
        """Arm 1 vs Arm 4: same edge count, same degrees, different structure.

        A count-keyed lever returns the same number for both, which makes the
        matched-arm comparison a guaranteed null. One pinned fixture, per review.
        """
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        model = MockSTGNN(graph_sensitivity=0.9)
        arm1 = self._pinned(fold, self.ARM1_EDGES, "arm1")
        arm4 = self._pinned(fold, self.ARM4_EDGES, "arm4")
        self.assertEqual(len(self.ARM1_EDGES), len(self.ARM4_EDGES))
        self.assertNotEqual(
            model.fit_predict(fold, origin, arm1, data).value,   # type: ignore[arg-type]
            model.fit_predict(fold, origin, arm4, data).value,   # type: ignore[arg-type]
        )

    def test_the_fixture_really_is_degree_preserving(self) -> None:
        """Otherwise the test above is only a different-graphs test."""
        import collections
        for index in (0, 1):
            self.assertEqual(
                collections.Counter(e[index] for e in self.ARM1_EDGES),
                collections.Counter(e[index] for e in self.ARM4_EDGES),
            )
        self.assertNotEqual(sorted(self.ARM1_EDGES), sorted(self.ARM4_EDGES))

    def test_edge_order_does_not_change_the_prediction(self) -> None:
        """The signature is over the edge SET; emission order must not matter."""
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        model = MockSTGNN(graph_sensitivity=0.9)
        forward = self._pinned(fold, self.ARM1_EDGES, "arm1")
        reversed_order = self._pinned(fold, list(reversed(self.ARM1_EDGES)), "arm1")
        self.assertEqual(
            model.fit_predict(fold, origin, forward, data).value,          # type: ignore[arg-type]
            model.fit_predict(fold, origin, reversed_order, data).value,   # type: ignore[arg-type]
        )

    def test_no_graph_and_an_empty_graph_are_indistinguishable(self) -> None:
        """Arm 5 and a zero-edge fallback must not be separable by the model."""
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        model = MockSTGNN(graph_sensitivity=0.9)
        empty = MockNoGraphEstimator().estimate(fold, SERIES)
        self.assertEqual(
            model.fit_predict(fold, origin, None, data).value,
            model.fit_predict(fold, origin, empty, data).value,
        )

    def test_zero_sensitivity_gives_the_same_answer_across_every_arm(self) -> None:
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        model = MockSTGNN(graph_sensitivity=0.0)
        values = {model.fit_predict(fold, origin, graph, data).value  # type: ignore[arg-type]
                  for graph in self._graphs(fold)}
        self.assertEqual(len(values), 1)

    def test_nonzero_sensitivity_moves_with_the_graph(self) -> None:
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        model = MockSTGNN(graph_sensitivity=0.5)
        empty = model.fit_predict(fold, origin, MockNoGraphEstimator().estimate(fold, SERIES), data)
        dense = model.fit_predict(
            fold, origin, MockEdgeEstimator(density=1.0).estimate(fold, SERIES), data)
        self.assertNotEqual(empty.value, dense.value)

    def test_two_different_seeds_give_different_values_when_noise_is_on(self) -> None:
        """The sibling test passes the same seed on both sides, so it cannot see
        the seed being ignored entirely: dropping `seed` from the jitter draw
        leaves it green."""
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        model = MockSTGNN(graph_sensitivity=0.3, noise=0.1)
        self.assertNotEqual(
            model.fit_predict(fold, origin, None, data, seed=7).value,
            model.fit_predict(fold, origin, None, data, seed=8).value,
        )

    def test_is_deterministic_given_fold_origin_seed_and_graph(self) -> None:
        fold = blueprint_folds(6)[0]
        data = series_data(fold)
        origin = fold.test_origins[0]
        graph = MockEdgeEstimator(density=0.5).estimate(fold, SERIES)
        model = MockSTGNN(graph_sensitivity=0.3, noise=0.1)
        self.assertEqual(
            model.fit_predict(fold, origin, graph, data, seed=7).value,
            MockSTGNN(graph_sensitivity=0.3, noise=0.1).fit_predict(
                fold, origin, graph, data, seed=7).value,
        )


class SyntheticEconomyTests(unittest.TestCase):
    """Invariant 5 in miniature: one known edge, and it must be the right one."""

    def test_declares_exactly_one_true_edge(self) -> None:
        economy = SyntheticEconomy()
        self.assertEqual(economy.true_edges, {("driver", "target")})
        self.assertIn("driver", economy.series_ids)
        self.assertEqual(len(economy.series_ids), economy.n_series)

    def test_driver_leads_target_and_not_the_reverse(self) -> None:
        """The lead is real: target correlates with the driver's past, not its future."""
        economy = SyntheticEconomy(n_months=360, lead_months=3, signal=0.8)
        values = economy.generate()
        driver, target = values["driver"], values["target"]
        lead = _correlation(driver[:-3], target[3:])
        lag = _correlation(driver[3:], target[:-3])
        self.assertGreater(lead, 0.5)
        self.assertLess(abs(lag), 0.2)

    def test_is_reproducible_from_its_seed(self) -> None:
        self.assertEqual(SyntheticEconomy().generate(), SyntheticEconomy().generate())

    def test_generated_values_match_a_pinned_digest(self) -> None:
        """The golden value. This is what catches a per-process salt.

        Comparing two calls inside one process cannot see a hash that is stable
        *within* a process and salted *between* them — which is exactly what
        Python's randomized string hashing gives you, and exactly what the
        "fresh machine" wording in Invariant 6 is about. Swapping `_stable_unit`
        for a salted `hash()` leaves every same-process equality test green.

        A literal digest fails on the first run under any such change, because
        the recorded value was produced by a different process than the one
        checking it. If this test fails after a deliberate change to
        `SyntheticEconomy` or `_stable_unit`, re-pin it — but confirm the new
        digest is stable across two separate interpreter invocations first,
        otherwise you are pinning a salt.
        """
        generated = SyntheticEconomy().generate()
        payload = json.dumps(
            {name: [repr(value) for value in values]
             for name, values in sorted(generated.items())},
            sort_keys=True, separators=(",", ":"),
        )
        self.assertEqual(
            hashlib.sha256(payload.encode()).hexdigest(),
            "e8994d6e7ccf8aed4bbd6f94c2c353f37aab93a117b8664452432b7903e54e5d",
        )


class RunManifestTests(unittest.TestCase):
    def test_manifest_is_a_valid_experiment_run(self) -> None:
        """ExperimentRun pins its identity shapes, so the doubles must supply real ones."""
        run = mock_run_manifest(MockSTGNN(graph_sensitivity=0.3), seed=7)
        self.assertEqual(len(run.code_commit), 40)
        self.assertEqual(len(run.manifest_hash), 64)
        self.assertEqual(run.hyperparameters["graph_sensitivity"], 0.3)

    def test_manifest_hash_separates_two_mock_runs(self) -> None:
        first = mock_run_manifest(MockSTGNN(graph_sensitivity=0.0), seed=1)
        second = mock_run_manifest(MockSTGNN(graph_sensitivity=0.5), seed=1)
        self.assertNotEqual(first.manifest_hash, second.manifest_hash)

    def test_manifest_is_reproducible(self) -> None:
        self.assertEqual(
            mock_run_manifest(MockConstantForecaster(), seed=3).manifest_hash,
            mock_run_manifest(MockConstantForecaster(), seed=3).manifest_hash,
        )


def _correlation(left: list[float], right: list[float]) -> float:
    count = min(len(left), len(right))
    left, right = left[:count], right[:count]
    mean_left, mean_right = sum(left) / count, sum(right) / count
    covariance = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right))
    spread_left = math.sqrt(sum((a - mean_left) ** 2 for a in left))
    spread_right = math.sqrt(sum((b - mean_right) ** 2 for b in right))
    return covariance / (spread_left * spread_right)


if __name__ == "__main__":
    unittest.main()
