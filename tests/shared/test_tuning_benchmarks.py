"""Task 6a.1.2 (build plan 4.2, Stage 3d): the six benchmark identities and adapters.

What these tests are for, and what they deliberately do not do
-------------------------------------------------------------
Three claims have to be checkable without running a validation period:

1. the registry rows reach an estimator — S1-S3 are the printed orders, S4 is
   the 72-order training-only AICc rule, X1-X13 map onto the pinned CPU
   parameter set;
2. the C.5 numerical policy is real — every rung is recorded, a non-converged or
   unstable order is *excluded* from the IC ranking rather than patched, exact
   ties resolve by the preassigned lexicographic tuple, and a fallback is
   labelled while a failed fallback stays a failure;
3. the bridge is honest — no estimator matching this seam's shape is wired in
   (bridge_baseline.bridge_benchmark is batched differently), so the seam
   raises and fabricates nothing.

The full 72-order family is verified as data (``S4_SEARCH.orders()``) and the
selection rule is exercised end to end on a bounded synthetic space, because
fitting all 72 orders on a synthetic series costs about four minutes and the
specification forbids running them across the validation period at this stage.
The adapter is separately shown to bind the approved family, so the bounded
space is a test input and not a policy change.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest
import unittest.mock
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from abacus_core.benchmarks.features import build_pool_feature_table
from abacus_core.benchmarks.sarima_baseline import (
    DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER, SARIMABenchmark, fit_with_ladder, select_order_by_aicc,
)
from abacus_core.experiment_contracts import ContractViolation, Forecast
from abacus_core.timing import FoldWindow, TimingPolicy, build_monthly_folds
from abacus_core.tuning import benchmarks
from abacus_core.tuning.benchmarks import (
    BRIDGE_BLOCKER,
    NUMERICAL_POLICY,
    S4_SEARCH,
    BridgeUnavailable,
    SarimaAttempt,
    SarimaCandidate,
    SarimaOrderRule,
    SarimaOrderSearch,
    benchmark_catalogue,
    benchmark_registry,
    bridge_adapter,
    bridge_readiness,
    order_key,
    rank_aicc,
    require_cpu_only,
    sarima_adapter,
    sarima_order_selection,
    sarima_orders,
    xgboost_adapter,
    xgboost_feature_depths,
    xgboost_feature_matches_profile,
    xgboost_params,
    xgboost_profile,
)
from abacus_core.tuning.providers import ReadinessError
from abacus_core.tuning.registry import (
    BRIDGE_PROFILES,
    SARIMA_RULES,
    XGBOOST_PROFILES,
)

HORIZON = 1
#: C.5's registered airline fallback is S1's order, and it now has to be named at every
#: call: a local default here is how the two S4 implementations came to disagree.
TEST_ORDER: tuple[int, int, int] = (0, 1, 1)
TEST_SEASONAL_ORDER: tuple[int, int, int, int] = (0, 1, 1, 12)
N_MONTHS = 96
RELEASE_LAG_DAYS = 45
AIRLINE = ((0, 1, 1), (0, 1, 1, 12))
S2_ORDER = ((1, 1, 1), (0, 1, 1, 12))

#: A bounded S4 space: the same selection machinery, four orders instead of 72,
#: so the rule can be exercised end to end in about a second.  The approved
#: family is asserted separately and the adapter is shown to use it.
SMALL_SPACE = SarimaOrderSearch(
    p_values=(0, 1), q_values=(0, 1), P_values=(0,), Q_values=(0,), D_values=(0,)
)

#: An order deliberately knocked out of the ranking in the exclusion test.
EXCLUDED_ORDER = ((1, 1, 0), (0, 0, 0, 12))


def build_fold(horizon: int = HORIZON) -> FoldWindow:
    month_ends = pd.date_range("2000-01-31", periods=N_MONTHS, freq="ME")
    policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=6,
        embargo_months=3,
        purge_months=horizon,
        stage_id="test-6a.1.2",
    )
    return build_monthly_folds(month_ends, policy, n_folds=1, min_train_months=60)[0]


def build_level(fold: FoldWindow, seed: int = 0) -> pd.Series[float]:
    """A smooth, strictly positive synthetic price level with mild seasonality."""
    rng = np.random.default_rng(seed)
    n = len(fold.month_ends)
    month = np.arange(n)
    trend = 0.15 * month
    seasonal = 0.3 * np.sin(2 * np.pi * month / 12.0)
    noise = rng.normal(scale=0.05, size=n)
    return pd.Series(100.0 * np.exp((trend + seasonal + noise) / 100.0), index=range(n))


def build_known_at(fold: FoldWindow) -> pd.Series[pd.Timestamp]:
    known = [month_end + pd.Timedelta(days=RELEASE_LAG_DAYS) for month_end in fold.month_ends]
    return pd.Series(known, index=range(len(fold.month_ends)))


def build_features(level: pd.Series[float], *, lags: int, nodes: int = 3) -> pd.DataFrame:
    index = pd.period_range("2000-01", periods=len(level), freq="M")
    history = pd.DataFrame(
        {f"node{k}": level.to_numpy() * (1.0 + 0.01 * k) for k in range(nodes)}, index=index
    )
    return build_pool_feature_table(history, tuple(history.columns), lags=lags)


def failed_attempts(detail: str = "forced failure") -> tuple[SarimaAttempt, ...]:
    return tuple(
        SarimaAttempt(method, maxiter, "model default", "failed", detail)
        for method, maxiter in NUMERICAL_POLICY
    )


def failing_ladder(order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int]):
    """A ``SARIMABenchmark.fit`` that refuses every rung of one order and fits the rest."""
    real_fit = SARIMABenchmark.fit.__func__
    failing = (order, seasonal_order)

    def patched(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
        if (order, seasonal_order) == failing:
            raise ContractViolation("forced failure")
        return real_fit(
            cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
            order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter,
        )

    return unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(patched))


def everything_fails():
    """A ``SARIMABenchmark.fit`` that refuses every rung of every order."""
    def patched(cls, *args: object, **kwargs: object):
        raise ContractViolation("nothing fits")

    return unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(patched))


class Override:
    """A real fitted result with some attributes replaced; everything else reads through."""

    def __init__(self, fitted: object, **overrides: object) -> None:
        self._fitted = fitted
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> object:
        return getattr(self._fitted, name)


def nan_forecast(steps: int) -> SimpleNamespace:
    return SimpleNamespace(predicted_mean=np.full(steps, np.nan))


class BenchmarkTestCase(unittest.TestCase):
    """Shared synthetic inputs; warnings are silenced because the ladder explores bad orders."""

    def setUp(self) -> None:
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        self.fold = build_fold()
        self.level = build_level(self.fold)
        self.known_at = build_known_at(self.fold)


class SarimaOrderRuleTests(unittest.TestCase):
    def test_the_three_fixed_rules_are_the_printed_orders(self) -> None:
        rules = sarima_orders()
        self.assertEqual((rules["S1"].order, rules["S1"].seasonal_order), AIRLINE)
        self.assertEqual((rules["S2"].order, rules["S2"].seasonal_order), S2_ORDER)
        self.assertEqual((rules["S3"].order, rules["S3"].seasonal_order), ((2, 1, 0), (0, 1, 1, 12)))
        # S2 is the canonical module's own default, not a second copy of it.
        self.assertEqual(rules["S2"].order, DEFAULT_ORDER)
        self.assertEqual(rules["S2"].seasonal_order, DEFAULT_SEASONAL_ORDER)
        self.assertNotEqual(rules["S1"].order, rules["S3"].order)

    def test_the_rule_ids_match_the_registry_rows(self) -> None:
        self.assertEqual(sorted(sarima_orders()), sorted(rule.candidate_id for rule in SARIMA_RULES))
        self.assertEqual(len(sarima_orders()), 4)

    def test_s4_is_the_approved_search_and_not_a_fixed_order(self) -> None:
        s4 = sarima_orders()["S4"]
        self.assertIsNone(s4.order)
        self.assertIsNone(s4.seasonal_order)
        self.assertIsNotNone(s4.search)
        self.assertIs(s4.search, S4_SEARCH)

    def test_the_s4_family_is_the_exact_seventy_two_order_set(self) -> None:
        expected = {
            ((p, 1, q), (P, D, Q, 12))
            for p in (0, 1, 2)
            for q in (0, 1, 2)
            for P in (0, 1)
            for Q in (0, 1)
            for D in (0, 1)
        }
        orders = S4_SEARCH.orders()
        self.assertEqual(len(orders), 72)
        self.assertEqual(set(orders), expected)
        self.assertEqual(len(set(orders)), len(orders))
        for order, seasonal_order in orders:
            self.assertEqual(order[1], 1)
            self.assertEqual(seasonal_order[3], 12)

    def test_the_family_is_enumerated_in_the_tie_break_order(self) -> None:
        orders = S4_SEARCH.orders()
        self.assertEqual(list(orders), sorted(orders, key=lambda pair: order_key(*pair)))
        self.assertEqual(orders[0], ((0, 1, 0), (0, 0, 0, 12)))

    def test_a_rule_cannot_be_both_fixed_and_a_search(self) -> None:
        with self.assertRaises(ContractViolation):
            SarimaOrderRule("S9", (1, 1, 1), (0, 1, 1, 12), S4_SEARCH)
        with self.assertRaises(ContractViolation):
            SarimaOrderRule("S9")
        with self.assertRaises(ContractViolation):
            SarimaOrderRule("S9", (1, 1, 1))

    def test_an_unknown_rule_is_refused_before_any_fit(self) -> None:
        with self.assertRaises(ContractViolation):
            sarima_order_selection(
                build_fold(), HORIZON, build_level(build_fold()), build_known_at(build_fold()),
                rule_id="S9",
            )


class AiccRankingTests(unittest.TestCase):
    def candidate(
        self,
        order: tuple[int, int, int],
        seasonal_order: tuple[int, int, int, int],
        aicc: float | None,
    ) -> SarimaCandidate:
        return SarimaCandidate(order, seasonal_order, aicc, failed_attempts())

    def test_the_lowest_finite_aicc_wins(self) -> None:
        candidates = (
            self.candidate((0, 1, 0), (0, 0, 0, 12), 10.0),
            self.candidate((1, 1, 0), (0, 0, 0, 12), 9.5),
            self.candidate((2, 1, 0), (0, 0, 0, 12), 11.0),
        )
        best = rank_aicc(candidates)
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(best.order, (1, 1, 0))

    def test_an_exact_tie_goes_to_the_preassigned_lexicographic_tuple(self) -> None:
        tied = (
            self.candidate((1, 1, 1), (0, 1, 1, 12), 5.0),
            self.candidate((0, 1, 1), (1, 1, 1, 12), 5.0),
            self.candidate((0, 1, 0), (0, 0, 0, 12), 5.0),
        )
        # (0,1,0)(0,0,0,12) sorts before (0,1,1)(1,1,1,12) and (1,1,1)(0,1,1,12).
        self.assertEqual(order_key((0, 1, 0), (0, 0, 0, 12)), (0, 1, 0, 0, 0, 0, 12))
        for ordering in (tied, tuple(reversed(tied))):
            best = rank_aicc(ordering)
            assert best is not None
            self.assertEqual(best.order, (0, 1, 0))
            self.assertEqual(best.seasonal_order, (0, 0, 0, 12))

    def test_a_failed_or_undefined_candidate_is_excluded_not_patched(self) -> None:
        candidates = (
            self.candidate((0, 1, 0), (0, 0, 0, 12), None),
            self.candidate((0, 1, 1), (0, 0, 0, 12), float("nan")),
            self.candidate((1, 1, 0), (0, 0, 0, 12), float("inf")),
            self.candidate((1, 1, 1), (0, 0, 0, 12), 3.0),
        )
        best = rank_aicc(candidates)
        assert best is not None
        self.assertEqual(best.order, (1, 1, 1))
        self.assertEqual([candidate.admissible for candidate in candidates], [False, False, False, True])

    def test_no_admissible_candidate_ranks_to_nothing(self) -> None:
        self.assertIsNone(rank_aicc([self.candidate((0, 1, 0), (0, 0, 0, 12), None)]))
        self.assertIsNone(rank_aicc([]))


class NumericalPolicyTests(BenchmarkTestCase):
    def test_the_policy_is_the_fixed_ladder_in_order(self) -> None:
        self.assertEqual(
            NUMERICAL_POLICY,
            (("lbfgs", 200), ("nm", 1000), ("powell", 1000)),
        )

    def test_every_rung_is_recorded_and_the_first_success_stops_the_ladder(self) -> None:
        selection, fitted = sarima_order_selection(
            self.fold, HORIZON, self.level, self.known_at, rule_id="S1"
        )
        self.assertIsNotNone(fitted)
        self.assertFalse(selection.fallback)
        self.assertGreaterEqual(len(selection.attempts), 1)
        self.assertLessEqual(len(selection.attempts), len(NUMERICAL_POLICY))
        self.assertEqual(selection.attempts[-1].outcome, "accepted")
        self.assertEqual(selection.attempts[-1].method, NUMERICAL_POLICY[len(selection.attempts) - 1][0])
        self.assertEqual(selection.attempts[0].start, "model default")
        for attempt, (method, maxiter) in zip(selection.attempts, NUMERICAL_POLICY):
            self.assertEqual((attempt.method, attempt.maxiter), (method, maxiter))
        self.assertTrue(selection.aicc is not None and np.isfinite(selection.aicc))

    def test_a_total_ladder_failure_records_every_rung_and_raises_for_the_airline_rule(self) -> None:
        with everything_fails():
            with self.assertRaises(ContractViolation) as raised:
                sarima_order_selection(self.fold, HORIZON, self.level, self.known_at, rule_id="S1")
        self.assertIn("requested order is the fallback", str(raised.exception))

    def test_a_recorded_attempt_must_name_a_policy_rung(self) -> None:
        with self.assertRaises(ContractViolation):
            SarimaAttempt("not-a-method", 1, "model default", "failed", "x")
        with self.assertRaises(ContractViolation):
            SarimaAttempt("lbfgs", 200, "model default", "maybe", "x")

    def test_a_failed_order_is_excluded_from_the_ic_ranking(self) -> None:
        real_fit = SARIMABenchmark.fit.__func__

        def fake_fit(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                     seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            if (order, seasonal_order) == EXCLUDED_ORDER:
                raise ContractViolation("forced failure")
            return real_fit(
                cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter,
            )

        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(fake_fit)):
            selection, fitted = sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S4", space=SMALL_SPACE
            )
        self.assertIsNotNone(fitted)
        self.assertFalse(selection.fallback)
        excluded = [c for c in selection.candidates if not c.admissible]
        self.assertEqual([(c.order, c.seasonal_order) for c in excluded], [EXCLUDED_ORDER])
        self.assertEqual(selection.candidates_admissible, selection.candidates_evaluated - 1)
        self.assertNotEqual((selection.order, selection.seasonal_order), EXCLUDED_ORDER)
        self.assertTrue(any("forced failure" in line for line in selection.excluded))

    def test_a_fixed_rule_failure_falls_back_to_the_labelled_airline_rule(self) -> None:
        with failing_ladder((2, 1, 0), (0, 1, 1, 12)):
            selection, fitted = sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S3"
            )
        self.assertIsNotNone(fitted)
        self.assertTrue(selection.fallback)
        self.assertEqual(selection.rule_id, "S3")
        self.assertEqual((selection.order, selection.seasonal_order), AIRLINE)
        self.assertTrue(selection.aicc is not None and np.isfinite(selection.aicc))

    def test_an_s4_failure_falls_back_to_the_labelled_airline_rule(self) -> None:
        # Every bounded-space order fails, so the ranking is empty and the airline
        # ladder runs; the airline order itself is left working.
        real_fit = SARIMABenchmark.fit.__func__

        def only_airline(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                         seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            if (order, seasonal_order) != AIRLINE:
                raise ContractViolation("forced failure")
            return real_fit(
                cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter,
            )

        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(only_airline)):
            selection, fitted = sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S4", space=SMALL_SPACE
            )
        self.assertIsNotNone(fitted)
        self.assertTrue(selection.fallback)
        self.assertEqual((selection.order, selection.seasonal_order), AIRLINE)
        self.assertEqual(selection.candidates_evaluated, len(SMALL_SPACE.orders()) + 1)
        self.assertEqual(selection.candidates_admissible, 1)

    def test_an_s4_airline_fallback_with_a_nan_aicc_is_used_not_refused(self) -> None:
        """The fallback is a fixed order, not a ranked one: C.5 does not ask for its AICc."""
        real_fit = SARIMABenchmark.fit.__func__

        def only_airline(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                         seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            if (order, seasonal_order) != AIRLINE:
                raise ContractViolation("forced failure")
            fitted = real_fit(
                cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter,
            )
            return replace(fitted, model=Override(fitted.model, aicc=float("nan")))

        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(only_airline)):
            selection, _fitted = sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S4", space=SMALL_SPACE
            )
        self.assertTrue(selection.fallback)
        self.assertEqual((selection.order, selection.seasonal_order), AIRLINE)
        assert selection.aicc is not None
        self.assertTrue(np.isnan(selection.aicc))

    def test_a_failed_fallback_is_a_failure_not_a_third_attempt(self) -> None:
        with everything_fails():
            with self.assertRaises(ContractViolation) as raised:
                sarima_order_selection(
                    self.fold, HORIZON, self.level, self.known_at, rule_id="S3"
                )
        self.assertIn("airline fallback failed", str(raised.exception))


class SarimaS4CrossImplementationTests(BenchmarkTestCase):
    """D-093: S4 has one implementation, ``select_order_by_aicc``. The adapter calls it."""

    def test_both_implementations_pick_the_same_s4_winner(self) -> None:
        selection, fitted = sarima_order_selection(
            self.fold, HORIZON, self.level, self.known_at, rule_id="S4", space=SMALL_SPACE
        )
        found = select_order_by_aicc(
            self.fold, HORIZON, self.level, self.known_at, seed=0,
            candidate_orders=SMALL_SPACE.orders(),
            fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
        )
        self.assertEqual(
            (selection.order, selection.seasonal_order), (found.order, found.seasonal_order),
        )
        self.assertAlmostEqual(float(selection.aicc), found.aicc)
        self.assertAlmostEqual(found.aicc, float(found.benchmark.model.aicc))
        self.assertAlmostEqual(float(selection.aicc), float(fitted.aicc))

    def test_the_adapter_calls_select_order_by_aicc_once(self) -> None:
        real = select_order_by_aicc
        calls: list[tuple[object, ...]] = []

        def spy(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        with unittest.mock.patch.object(benchmarks, "select_order_by_aicc", spy):
            sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S4", space=SMALL_SPACE
            )
        self.assertEqual(len(calls), 1)



def lbfgs_stops_after_one_iteration():
    """Patch statsmodels' own ``SARIMAX.fit`` so L-BFGS returns unconverged after one step.

    That leaves Nelder-Mead to fit the order, which is where a warm start (from L-BFGS's
    estimates) and a cold one (from statsmodels' default) would differ.
    """
    real = SARIMAX.fit

    def fit(model_self, *args, **kwargs):
        if kwargs.get("method") == "lbfgs":
            kwargs["maxiter"] = 1
        return real(model_self, *args, **kwargs)

    return unittest.mock.patch.object(SARIMAX, "fit", fit)


class OneLadderAtEveryStageTests(BenchmarkTestCase):
    """C.5 (DU-009): one ladder for S1-S4 at validation and test, accepting only
    convergence, stable roots and finite forecasts."""

    def test_a_fixed_rule_delegates_to_fit_with_ladder_once(self) -> None:
        calls: list[dict[str, object]] = []
        real = fit_with_ladder

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        with unittest.mock.patch.object(benchmarks, "fit_with_ladder", spy, create=True):
            sarima_order_selection(self.fold, HORIZON, self.level, self.known_at, rule_id="S2")
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0]["order"], calls[0]["seasonal_order"]), S2_ORDER)
        self.assertEqual(
            (calls[0]["fallback_order"], calls[0]["fallback_seasonal_order"]), AIRLINE,
        )

    def test_validation_and_test_fit_a_fixed_rule_identically_when_lbfgs_fails(self) -> None:
        with lbfgs_stops_after_one_iteration():
            validation = sarima_adapter(self.fold, HORIZON, self.level, self.known_at, 0, "S2")
            test, fell_back, attempts = fit_with_ladder(
                self.fold, HORIZON, self.level, self.known_at,
                order=S2_ORDER[0], seasonal_order=S2_ORDER[1],
                fallback_order=AIRLINE[0], fallback_seasonal_order=AIRLINE[1],
            )
        # The case the test is for: L-BFGS failed and a later rung fitted the order.
        self.assertFalse(fell_back)
        self.assertFalse(attempts[0].converged)
        self.assertEqual([a.outcome for a in validation.selection.attempts][0], "failed")
        np.testing.assert_array_equal(validation.benchmark.model.params, test.model.params)
        self.assertEqual(
            [f.value for f in validation.predict()], [f.value for f in test.predict()],
        )

    def test_a_non_finite_forecast_fails_the_rung_on_the_validation_stage(self) -> None:
        real = SARIMAX.fit

        def fit(model_self, *args, **kwargs):
            fitted = real(model_self, *args, **kwargs)
            if tuple(model_self.order) != S2_ORDER[0]:
                return fitted
            return Override(fitted, get_forecast=nan_forecast)

        with unittest.mock.patch.object(SARIMAX, "fit", fit):
            selection, _fitted = sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S2"
            )
        self.assertTrue(selection.fallback)
        self.assertEqual((selection.order, selection.seasonal_order), AIRLINE)

    def test_a_fixed_rule_with_a_nan_aicc_is_accepted_not_substituted(self) -> None:
        """A NaN AICc makes an order unrankable, not unusable: C.5 does not list it."""
        real = SARIMAX.fit

        def fit(model_self, *args, **kwargs):
            fitted = real(model_self, *args, **kwargs)
            return Override(fitted, aicc=float("nan")) if tuple(model_self.order) == S2_ORDER[0] else fitted

        with unittest.mock.patch.object(SARIMAX, "fit", fit):
            selection, _fitted = sarima_order_selection(
                self.fold, HORIZON, self.level, self.known_at, rule_id="S2"
            )
        self.assertFalse(selection.fallback)
        self.assertEqual((selection.order, selection.seasonal_order), S2_ORDER)
        assert selection.aicc is not None
        self.assertTrue(np.isnan(selection.aicc))

class SarimaAdapterTests(BenchmarkTestCase):
    def test_the_adapter_returns_the_canonical_benchmark_for_the_rule(self) -> None:
        result = sarima_adapter(self.fold, HORIZON, self.level, self.known_at, 0, "S1")
        self.assertEqual(result.selection.rule_id, "S1")
        self.assertFalse(result.selection.fallback)
        self.assertEqual((result.selection.order, result.selection.seasonal_order), AIRLINE)
        self.assertEqual(result.benchmark.seed, 0)
        self.assertEqual(result.benchmark.horizon, HORIZON)
        forecasts = result.predict()
        self.assertEqual(len(forecasts), len(self.fold.test_positions))
        for forecast, origin in zip(forecasts, self.fold.test_origins):
            self.assertIsInstance(forecast, Forecast)
            self.assertEqual(forecast.origin, origin)
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(HORIZON))
            self.assertEqual(forecast.target_object, Forecast.FROZEN_TARGET_OBJECT)
            self.assertTrue(np.isfinite(forecast.value))

    def test_s2_is_the_existing_default_order(self) -> None:
        result = sarima_adapter(self.fold, HORIZON, self.level, self.known_at, 1, "S2")
        self.assertEqual((result.selection.order, result.selection.seasonal_order), S2_ORDER)
        self.assertEqual(result.benchmark.seed, 1)

    def test_the_selection_reads_training_positions_only(self) -> None:
        clean, _ = sarima_order_selection(
            self.fold, HORIZON, self.level, self.known_at, rule_id="S4", space=SMALL_SPACE
        )
        garbage = self.level.copy()
        garbage.iloc[self.fold.train_positions[-1] + 1:] = 1.0e6
        perturbed, _ = sarima_order_selection(
            self.fold, HORIZON, garbage, self.known_at, rule_id="S4", space=SMALL_SPACE
        )
        self.assertEqual(
            (clean.order, clean.seasonal_order), (perturbed.order, perturbed.seasonal_order)
        )
        assert clean.aicc is not None and perturbed.aicc is not None
        self.assertAlmostEqual(clean.aicc, perturbed.aicc, places=10)

    def test_the_adapter_binds_the_approved_s4_family(self) -> None:
        captured: dict[str, object] = {}
        real = benchmarks.select_order_by_aicc

        def spy(*args, **kwargs):
            captured["orders"] = kwargs.get("candidate_orders")
            bounded = dict(kwargs)
            bounded["candidate_orders"] = SMALL_SPACE.orders()
            return real(*args, **bounded)

        with unittest.mock.patch.object(benchmarks, "select_order_by_aicc", spy):
            result = sarima_adapter(self.fold, HORIZON, self.level, self.known_at, 0, "S4")
        self.assertEqual(captured["orders"], S4_SEARCH.orders())
        self.assertEqual(result.selection.rule_id, "S4")
        self.assertFalse(result.selection.fallback)
        self.assertGreaterEqual(len(result.predict()), 1)

    def test_an_unknown_rule_or_a_test_period_fold_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            sarima_adapter(self.fold, HORIZON, self.level, self.known_at, 0, "S9")
        test_fold = replace(self.fold, fold_id=40)
        with self.assertRaises(ContractViolation):
            sarima_adapter(test_fold, HORIZON, self.level, self.known_at, 0, "S1")


class XGBoostAdapterTests(BenchmarkTestCase):
    def test_x1_maps_to_its_row(self) -> None:
        params = xgboost_params(xgboost_profile("X1"))
        self.assertEqual(params["eta"], 0.03)
        self.assertEqual(params["n_estimators"], 100)
        self.assertEqual(params["max_depth"], 2)
        self.assertEqual(params["min_child_weight"], 5)

    def test_x13_maps_to_the_source_default_row(self) -> None:
        params = xgboost_params(xgboost_profile("X13"))
        self.assertEqual(params["eta"], 0.3)
        self.assertEqual(params["n_estimators"], 500)
        self.assertEqual(params["max_depth"], 6)
        self.assertEqual(params["min_child_weight"], 1)

    def test_the_pinned_cpu_defaults_survive_every_profile(self) -> None:
        for profile in XGBOOST_PROFILES:
            with self.subTest(profile=profile.candidate_id):
                params = xgboost_params(profile)
                self.assertEqual(params["objective"], "reg:squarederror")
                self.assertEqual(params["subsample"], 1.0)
                self.assertEqual(params["colsample_bytree"], 1.0)
                self.assertEqual(params["reg_lambda"], 1.0)
                self.assertEqual(params["reg_alpha"], 0.0)
                self.assertEqual(params["gamma"], 0.0)
                self.assertEqual(params["device"], "cpu")
                self.assertEqual(params["tree_method"], "hist")
                self.assertNotIn("random_state", params)
                self.assertNotIn("seed", params)

    def test_every_x_row_is_reachable_and_unknown_ids_are_refused(self) -> None:
        self.assertEqual(
            [xgboost_profile(profile.candidate_id).candidate_id for profile in XGBOOST_PROFILES],
            [f"X{index}" for index in range(1, 14)],
        )
        with self.assertRaises(ContractViolation):
            xgboost_profile("X14")

    def test_the_feature_table_depth_is_checked_against_the_row(self) -> None:
        three = build_features(self.level, lags=3)
        six = build_features(self.level, lags=6)
        self.assertEqual(set(xgboost_feature_depths(tuple(three.columns)).values()), {3})
        self.assertTrue(xgboost_feature_matches_profile(three, xgboost_profile("X1")))
        self.assertFalse(xgboost_feature_matches_profile(three, xgboost_profile("X13")))
        self.assertTrue(xgboost_feature_matches_profile(six, xgboost_profile("X13")))

    def test_a_mismatched_lag_depth_is_refused_rather_than_fit(self) -> None:
        three = build_features(self.level, lags=3)
        target = pd.Series(self.level.to_numpy(), index=range(len(self.level)))
        with self.assertRaises(ContractViolation):
            xgboost_adapter(self.fold, HORIZON, three, target, self.known_at, 0, "X13")

    def test_the_adapter_fits_and_predicts_on_the_common_origins(self) -> None:
        features = build_features(self.level, lags=3)
        target = pd.Series(self.level.to_numpy(), index=range(len(self.level)))
        result = xgboost_adapter(self.fold, HORIZON, features, target, self.known_at, 2, "X1")
        self.assertEqual(result.profile.candidate_id, "X1")
        self.assertEqual(result.benchmark.seed, 2)
        forecasts = result.predict(features)
        self.assertEqual(len(forecasts), len(self.fold.test_positions))
        for forecast, origin in zip(forecasts, self.fold.test_origins):
            self.assertEqual(forecast.origin, origin)
            self.assertEqual(forecast.seed, 2)
            self.assertTrue(np.isfinite(forecast.value))

    def test_a_six_lag_table_fits_the_six_lag_row(self) -> None:
        features = build_features(self.level, lags=6)
        target = pd.Series(self.level.to_numpy(), index=range(len(self.level)))
        result = xgboost_adapter(self.fold, HORIZON, features, target, self.known_at, 0, "X13")
        self.assertEqual(result.params["n_estimators"], 500)
        self.assertEqual(len(result.predict(features)), len(self.fold.test_positions))


class FakeBridgeModel:
    """A stand-in for an adopted bridge fit: it returns forecasts, it does not estimate."""

    def __init__(self, fold: FoldWindow, horizon: int, seed: int) -> None:
        self.fold = fold
        self.horizon = horizon
        self.seed = seed

    def predict(self) -> list[Forecast]:
        return [
            Forecast(
                fold=self.fold,
                origin=origin,
                horizon=self.horizon,
                target_date=origin + pd.offsets.MonthEnd(self.horizon),
                model_id="bridge_injected_test_double",
                arm="benchmark",
                seed=self.seed,
                value=0.0,
                target_object=Forecast.FROZEN_TARGET_OBJECT,
            )
            for origin in self.fold.test_origins
        ]


class FakeBridgeEstimator:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str, int]] = []

    def fit(self, fold: FoldWindow, horizon: int, profile, *, seed: int = 0) -> FakeBridgeModel:
        self.calls.append((fold.fold_id, horizon, profile.candidate_id, seed))
        return FakeBridgeModel(fold, horizon, seed)


class BridgeReadinessTests(BenchmarkTestCase):
    def test_the_adapter_raises_and_names_the_shape_mismatch(self) -> None:
        for profile in BRIDGE_PROFILES:
            with self.subTest(profile=profile.candidate_id):
                with self.assertRaises(BridgeUnavailable) as raised:
                    bridge_adapter(self.fold, HORIZON, profile.candidate_id)
                self.assertIn("bridge_baseline", str(raised.exception))
                self.assertIn(profile.candidate_id, str(raised.exception))

    def test_the_error_is_a_readiness_error_not_a_silent_default(self) -> None:
        with self.assertRaises(ReadinessError):
            bridge_adapter(self.fold, HORIZON, "B1")
        self.assertTrue(issubclass(BridgeUnavailable, ReadinessError))

    def test_readiness_is_blocked_with_the_reason_and_ready_only_with_a_seam(self) -> None:
        blocked = bridge_readiness()
        self.assertEqual(blocked.state, "blocked")
        self.assertEqual(blocked.reasons, (BRIDGE_BLOCKER,))
        self.assertIn("bridge_baseline", BRIDGE_BLOCKER)
        self.assertEqual(bridge_readiness(FakeBridgeEstimator()).state, "ready")

    def test_an_injected_estimator_is_used_and_its_profile_is_the_registry_row(self) -> None:
        estimator = FakeBridgeEstimator()
        result = bridge_adapter(self.fold, HORIZON, "B4", 3, estimator)
        self.assertEqual(estimator.calls, [(self.fold.fold_id, HORIZON, "B4", 3)])
        self.assertEqual(result.profile.candidate_id, "B4")
        self.assertEqual(result.profile.cpi_ar_lags, (0, 1, 2))
        self.assertEqual(result.profile.market_lag_count, 3)
        self.assertEqual(len(result.predict()), len(self.fold.test_positions))

    def test_an_unknown_configuration_is_refused_before_the_seam(self) -> None:
        with self.assertRaises(ContractViolation):
            bridge_adapter(self.fold, HORIZON, "B7", 0, FakeBridgeEstimator())

    def test_a_seam_result_without_predict_is_refused(self) -> None:
        class Broken:
            def fit(self, fold, horizon, profile, *, seed=0):
                return object()

        with self.assertRaises(ContractViolation):
            bridge_adapter(self.fold, HORIZON, "B1", 0, Broken())


class CatalogueTests(unittest.TestCase):
    def test_all_six_identities_are_listed_in_specification_order(self) -> None:
        self.assertEqual(
            [entry.benchmark_id for entry in benchmark_catalogue()],
            [
                "matched_random_walk",
                "atkeson_ohanian",
                "seasonal_naive",
                "bridge",
                "sarima",
                "xgboost",
            ],
        )
        self.assertEqual(
            [entry.spec_section for entry in benchmark_catalogue()],
            ["C.1", "C.2", "C.3", "C.4", "C.5", "C.6"],
        )

    def test_the_three_fixed_benchmarks_carry_no_candidate_rows(self) -> None:
        registry = benchmark_registry()
        for benchmark_id in ("matched_random_walk", "atkeson_ohanian", "seasonal_naive"):
            entry = registry[benchmark_id]
            self.assertEqual(entry.status, "fixed")
            self.assertEqual(entry.candidate_ids, ())
            self.assertEqual(entry.coverage, "fixed_rule")

    def test_the_three_tuned_benchmarks_carry_their_registry_rows(self) -> None:
        registry = benchmark_registry()
        self.assertEqual(
            registry["bridge"].candidate_ids,
            tuple(profile.candidate_id for profile in BRIDGE_PROFILES),
        )
        self.assertEqual(
            registry["sarima"].candidate_ids,
            tuple(rule.candidate_id for rule in SARIMA_RULES),
        )
        self.assertEqual(
            registry["xgboost"].candidate_ids,
            tuple(profile.candidate_id for profile in XGBOOST_PROFILES),
        )
        for benchmark_id in ("bridge", "sarima", "xgboost"):
            self.assertEqual(registry[benchmark_id].status, "tuned")

    def test_coverage_is_honest_about_what_is_implemented(self) -> None:
        registry = benchmark_registry()
        self.assertEqual(registry["sarima"].coverage, "implemented")
        self.assertEqual(registry["xgboost"].coverage, "implemented")
        self.assertEqual(registry["bridge"].coverage, "injected")
        self.assertEqual(registry["bridge"].readiness.state, "blocked")
        for benchmark_id in ("sarima", "xgboost", "matched_random_walk", "atkeson_ohanian",
                             "seasonal_naive"):
            self.assertEqual(registry[benchmark_id].readiness.state, "ready")

    def test_the_catalogue_names_its_adapter(self) -> None:
        registry = benchmark_registry()
        self.assertEqual(registry["sarima"].adapter, "sarima_adapter")
        self.assertEqual(registry["xgboost"].adapter, "xgboost_adapter")
        self.assertEqual(registry["bridge"].adapter, "bridge_adapter")
        self.assertEqual(registry["bridge"].note, BRIDGE_BLOCKER)

    def test_a_fixed_benchmark_cannot_grow_a_tunable_row(self) -> None:
        entry = benchmark_registry()["matched_random_walk"]
        with self.assertRaises(ContractViolation):
            replace(entry, candidate_ids=("A1",))
        tuned = benchmark_registry()["sarima"]
        with self.assertRaises(ContractViolation):
            replace(tuned, candidate_ids=())


class CpuEnforcementTests(unittest.TestCase):
    def test_the_guard_passes_for_every_emitted_parameter_set(self) -> None:
        self.assertIsNone(require_cpu_only())
        for profile in XGBOOST_PROFILES:
            with self.subTest(profile=profile.candidate_id):
                require_cpu_only()
                self.assertEqual(xgboost_params(profile)["device"], "cpu")

    def test_the_module_cannot_reach_a_cuda_device(self) -> None:
        source = Path(benchmarks.__file__).read_text(encoding="utf-8")
        self.assertNotIn("torch", source)
        self.assertNotIn("torch.cuda", source)
        self.assertNotIn('"cuda:', source)
        self.assertNotIn("gpu_hist", source)
        self.assertNotIn("device='cuda'", source)

    def test_no_adapter_accepts_an_accelerator_argument(self) -> None:
        for function in (sarima_adapter, xgboost_adapter, bridge_adapter):
            parameters = set(inspect.signature(function).parameters)
            self.assertEqual(parameters & {"device", "gpu", "cuda"}, set())

    def test_the_guard_catches_an_adapter_that_grows_a_device_argument(self) -> None:
        def leaky(fold, horizon, cpi_level, cpi_known_at, seed, s_id, device="cuda"):
            return None

        with unittest.mock.patch.object(benchmarks, "sarima_adapter", leaky):
            with self.assertRaises(ContractViolation) as raised:
                require_cpu_only()
        self.assertIn("device", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
