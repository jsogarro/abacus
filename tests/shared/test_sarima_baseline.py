"""Tests for the Task 5.1.1 univariate SARIMA CPI benchmark."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
import unittest.mock

import numpy as np
import pandas as pd

from abacus_core.benchmarks import sarima_baseline
from abacus_core.benchmarks.sarima_baseline import (
    AICC_METHOD_LADDER, AICC_METHOD_MAXITER, DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER,
    SARIMABenchmark, _assert_fit_is_stable, asof_cpi_inputs, fit_with_ladder, iter_aicc_candidate_orders,
    select_order_by_aicc,
)
from abacus_core.experiment_contracts import ContractViolation, Forecast
from abacus_core.timing import FoldWindow, TimingPolicy, build_monthly_folds
from abacus_core.tuning.benchmarks import order_key

HORIZON = 1
N_MONTHS = 200
#: Order/seasonal_order pair the tests fit with: d=1 removes the fixture's
#: deterministic trend before the AR term, so the fitted root sits well
#: outside the unit circle instead of approximating the trend with a
#: near-unit AR coefficient (which (1, 0, 0) on a trending series does).
TEST_ORDER: tuple[int, int, int] = (1, 1, 0)
TEST_SEASONAL_ORDER: tuple[int, int, int, int] = (0, 0, 0, 0)
#: A typical CPI publication lag: a month's value becomes available to the
#: state walk partway through the following-following month, not instantly.
RELEASE_LAG_DAYS = 45


def _build_fold(horizon: int = HORIZON) -> FoldWindow:
    month_ends = pd.date_range("2000-01-31", periods=N_MONTHS, freq="ME")
    policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=6,
        embargo_months=3,
        purge_months=horizon,
        stage_id="test-5.1.1",
    )
    folds = build_monthly_folds(month_ends, policy, n_folds=1, min_train_months=120)
    return folds[0]


def _build_cpi_level(fold: FoldWindow, seed: int = 0) -> pd.Series[float]:
    """A smooth, strictly positive synthetic 'price level' with mild seasonality.

    The noise term is i.i.d., not cumulative: an AR(1) fit after first
    differencing the deterministic trend should find a damped, comfortably
    stable root, not one sitting on the unit circle.
    """
    rng = np.random.default_rng(seed)
    n = len(fold.month_ends)
    month = np.arange(n)
    seasonal = 0.3 * np.sin(2 * np.pi * month / 12.0)
    trend = 0.15 * month
    noise = rng.normal(scale=0.05, size=n)
    level = 100.0 * np.exp((trend + seasonal + noise) / 100.0)
    return pd.Series(level, index=range(n))


def _build_cpi_known_at(fold: FoldWindow, lag_days: int = RELEASE_LAG_DAYS) -> pd.Series[pd.Timestamp]:
    """Each position's own release timestamp: its month end plus a fixed publication lag."""
    known_at = [month_end + pd.Timedelta(days=lag_days) for month_end in fold.month_ends]
    return pd.Series(known_at, index=range(len(fold.month_ends)))


class SARIMABenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fold = _build_fold()
        self.cpi_level = _build_cpi_level(self.fold)
        self.cpi_known_at = _build_cpi_known_at(self.fold)

    def _fit(self, fold: FoldWindow | None = None, cpi_level: pd.Series[float] | None = None,
             cpi_known_at: pd.Series[pd.Timestamp] | None = None, **kwargs: object) -> SARIMABenchmark:
        params: dict[str, object] = {"seed": 0, "order": TEST_ORDER, "seasonal_order": TEST_SEASONAL_ORDER}
        params.update(kwargs)
        return SARIMABenchmark.fit(
            fold if fold is not None else self.fold,
            HORIZON,
            cpi_level if cpi_level is not None else self.cpi_level,
            cpi_known_at if cpi_known_at is not None else self.cpi_known_at,
            **params,  # type: ignore[arg-type]
        )

    def test_fit_and_predict_round_trip(self) -> None:
        model = self._fit()
        forecasts = model.predict()
        self.assertEqual(len(forecasts), len(self.fold.test_positions))
        for forecast, origin in zip(forecasts, self.fold.test_origins):
            self.assertIsInstance(forecast, Forecast)
            self.assertEqual(forecast.origin, origin)
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(HORIZON))
            self.assertEqual(forecast.model_id, SARIMABenchmark.MODEL_ID)
            self.assertEqual(forecast.arm, SARIMABenchmark.ARM)
            self.assertEqual(forecast.seed, 0)
            self.assertEqual(forecast.target_object, Forecast.FROZEN_TARGET_OBJECT)
            self.assertTrue(np.isfinite(forecast.value))

    def test_fit_rejects_a_row_count_mismatch(self) -> None:
        with self.assertRaises(ContractViolation):
            self._fit(cpi_level=self.cpi_level.iloc[:-1])
        with self.assertRaises(ContractViolation):
            self._fit(cpi_known_at=self.cpi_known_at.iloc[:-1])

    def test_fit_rejects_non_positive_training_values(self) -> None:
        bad_level = self.cpi_level.copy()
        bad_level.iloc[self.fold.train_positions[0]] = -1.0
        with self.assertRaises(ContractViolation):
            self._fit(cpi_level=bad_level)

    def test_fit_rejects_non_finite_training_values(self) -> None:
        bad_level = self.cpi_level.copy()
        bad_level.iloc[self.fold.train_positions[-1]] = np.nan
        with self.assertRaises(ContractViolation):
            self._fit(cpi_level=bad_level)

    def test_fit_never_reads_training_values_outside_train_positions(self) -> None:
        """Perturbing the level only after train_end changes nothing about the fitted parameters."""
        model_a = self._fit()
        garbage_level = self.cpi_level.copy()
        train_end_position = self.fold.train_positions[-1]
        garbage_level.iloc[train_end_position + 1:] = 1.0e6
        model_b = self._fit(cpi_level=garbage_level)
        self.assertEqual(list(model_a.model.params), list(model_b.model.params))

    def test_predict_folds_in_released_history_before_each_origin(self) -> None:
        """Perturbing an already-released, pre-origin position moves that origin's forecast."""
        model_a = self._fit()
        values_a = [f.value for f in model_a.predict()]

        perturbed_level = self.cpi_level.copy()
        # The position right after train_end: released well before every test origin
        # at a 45-day lag, since origins are a purge+embargo gap plus 1+ months away.
        released_position = self.fold.train_positions[-1] + 1
        self.assertLessEqual(
            self.cpi_known_at.iloc[released_position], self.fold.test_origins[0],
        )
        perturbed_level.iloc[released_position] *= 1.5
        model_b = self._fit(cpi_level=perturbed_level)
        values_b = [f.value for f in model_b.predict()]
        self.assertNotEqual(values_a, values_b)

    def test_predict_ignores_a_position_not_yet_released_at_an_origin(self) -> None:
        """A position released after an origin does not move that origin's forecast."""
        model_a = self._fit()
        first_origin = self.fold.test_origins[0]
        first_origin_position = self.fold.test_positions[0]

        late_known_at = self.cpi_known_at.copy()
        # Move this position's own release to just after the first test origin.
        late_known_at.iloc[first_origin_position - 1] = first_origin + pd.Timedelta(days=1)
        model_b = self._fit(cpi_known_at=late_known_at)
        self.assertEqual(
            [f.value for f in model_a.predict()][0], [f.value for f in model_b.predict()][0],
        )

    def test_the_origins_own_month_is_never_substituted_for_the_forecast(self) -> None:
        """Mutating origin p's own value never moves forecast p itself.

        A later origin may legitimately fold an earlier test origin's
        now-released value into its own state once it has one; this checks
        only the mutated position's own forecast, never a later one.
        """
        baseline = [f.value for f in self._fit().predict()]
        for index, position in enumerate(self.fold.test_positions):
            mutated_level = self.cpi_level.copy()
            mutated_level.iloc[position] *= 2.0
            forecasts = self._fit(cpi_level=mutated_level).predict()
            self.assertEqual(forecasts[index].value, baseline[index])

    def test_multi_month_horizon(self) -> None:
        fold = _build_fold(horizon=3)
        cpi_level = _build_cpi_level(fold)
        cpi_known_at = _build_cpi_known_at(fold)
        model = SARIMABenchmark.fit(
            fold, 3, cpi_level, cpi_known_at, seed=0, order=TEST_ORDER, seasonal_order=TEST_SEASONAL_ORDER,
        )
        forecasts = model.predict()
        self.assertEqual(len(forecasts), len(fold.test_positions))
        for forecast, origin in zip(forecasts, fold.test_origins):
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(3))

    def test_order_is_forwarded_to_the_fitted_model(self) -> None:
        """Checked against the unfitted SARIMAX's own spec, not a real optimizer outcome.

        A real fit of (0, 1, 1) sits close enough to the convergence
        boundary that it converges on some CPU architectures and not
        others (observed in CI); stubbing `.fit()` makes this purely a
        parameter-forwarding check, with no optimizer involved at all.
        """
        class _StableStub:
            def __init__(self, model: object) -> None:
                self.model = model
                self.mle_retvals: dict[str, object] = {"converged": True}
                self.arroots = np.array([2.0])
                self.maroots = np.array([2.0])

            def get_forecast(self, steps: int) -> SimpleNamespace:
                return SimpleNamespace(predicted_mean=np.zeros(steps))

        def fake_fit(model_self: object, *args: object, **kwargs: object) -> "_StableStub":
            return _StableStub(model_self)

        with unittest.mock.patch(
            "abacus_core.benchmarks.sarima_baseline.SARIMAX.fit", fake_fit,
        ):
            model_ar = self._fit()
            model_ma = self._fit(order=(0, 1, 1))
        self.assertEqual(model_ar.model.model.order, TEST_ORDER)
        self.assertEqual(model_ma.model.model.order, (0, 1, 1))

    def test_default_order_fits_stably_on_a_real_shaped_series(self) -> None:
        """The airline default is never exercised by the other tests above; check it fits at all."""
        model = SARIMABenchmark.fit(
            self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
        )
        forecasts = model.predict()
        self.assertEqual(len(forecasts), len(self.fold.test_positions))
        self.assertTrue(all(np.isfinite(f.value) for f in forecasts))


class AsofCpiInputsTests(unittest.TestCase):
    """DU-011: SARIMA reads as-of levels, like every other benchmark, not first release."""

    def setUp(self) -> None:
        self.fold = _build_fold()
        self.first_release = _build_cpi_level(self.fold)
        self.known_at = _build_cpi_known_at(self.fold)
        self.periods = pd.PeriodIndex(self.fold.month_ends, freq="M")

    def _asof(self, position: int, revised_at: pd.Timestamp):
        """Snapshots whose one revised month (x1.1) shows only from ``revised_at`` on."""
        def snapshot(date: pd.Timestamp) -> pd.Series:
            values = self.first_release.to_numpy().copy()
            if date >= revised_at:
                values[position] *= 1.1
            return pd.Series(values, index=self.periods)
        return snapshot

    def test_a_revision_before_the_fold_reaches_the_estimation_rows(self) -> None:
        position = 5
        asof = self._asof(position, self.known_at.iloc[position] + pd.Timedelta(days=200))
        level, known_at = asof_cpi_inputs(self.fold, self.first_release, self.known_at, asof)
        self.assertAlmostEqual(level.iloc[position], self.first_release.iloc[position] * 1.1)
        self.assertEqual(level.drop(position).tolist(), self.first_release.drop(position).tolist())
        self.assertIs(known_at, self.known_at)

    def test_a_revision_after_the_fold_starts_stays_out_of_the_estimation_rows(self) -> None:
        position = 5
        asof = self._asof(position, self.fold.test_start + pd.Timedelta(days=1))
        level, _ = asof_cpi_inputs(self.fold, self.first_release, self.known_at, asof)
        self.assertEqual(level.tolist(), self.first_release.tolist())

    def test_a_month_released_after_an_origin_waits_for_the_origin_that_folds_it_in(self) -> None:
        # Without the release gate the first origin would fold the month in early, from a
        # snapshot that predates its revision, and the later origin would never re-read it.
        first_origin = self.fold.test_origins[0]
        position = next(
            p for p in range(self.fold.train_positions[-1] + 1, self.fold.test_positions[-1])
            if self.known_at.iloc[p] > first_origin
        )
        folding_origin = next(
            o for o, op in zip(self.fold.test_origins, self.fold.test_positions)
            if op > position and self.known_at.iloc[position] <= o
        )
        self.assertGreater(folding_origin, first_origin)
        level, _ = asof_cpi_inputs(
            self.fold, self.first_release, self.known_at,
            self._asof(position, first_origin + pd.Timedelta(days=1)),
        )
        self.assertAlmostEqual(level.iloc[position], self.first_release.iloc[position] * 1.1)

    def test_a_walked_position_takes_the_value_known_at_the_origin_that_folds_it_in(self) -> None:
        position = self.fold.train_positions[-1] + 1
        first_origin = self.fold.test_origins[0]
        revised = asof_cpi_inputs(
            self.fold, self.first_release, self.known_at,
            self._asof(position, self.known_at.iloc[position]),
        )[0]
        self.assertAlmostEqual(revised.iloc[position], self.first_release.iloc[position] * 1.1)
        later = asof_cpi_inputs(
            self.fold, self.first_release, self.known_at,
            self._asof(position, first_origin + pd.Timedelta(days=1)),
        )[0]
        self.assertAlmostEqual(later.iloc[position], self.first_release.iloc[position])

    def test_a_month_a_snapshot_lacks_keeps_its_first_release_level(self) -> None:
        def empty(date: pd.Timestamp) -> pd.Series:
            return pd.Series([], index=pd.PeriodIndex([], freq="M"), dtype=float)
        level, _ = asof_cpi_inputs(self.fold, self.first_release, self.known_at, empty)
        self.assertEqual(level.tolist(), self.first_release.tolist())


class AnnualizationFormulaTests(unittest.TestCase):
    """A fake model with an exactly known, perfectly linear log-level path.

    ``true_level(p + h) - true_level(p) == slope * h`` for any ``p``, so the
    expected pi^h is computable by hand regardless of how many times
    ``predict`` has walked ``append`` forward by the time it reads a given
    origin — this exercises the real walk-forward and indexing, not a
    hand-rolled reimplementation of it, while still pinning down the exact
    number. Deleting the ``1200.0 /`` scale factor fails every case here.
    """

    class _LinearFakeFitted:
        def __init__(self, base: float, slope: float, anchor: int) -> None:
            self.base, self.slope, self.anchor = base, slope, anchor
            self.mle_retvals: dict[str, object] = {"converged": True}
            self.arroots: np.ndarray = np.array([])
            self.maroots: np.ndarray = np.array([])

        def _level(self, position: int) -> float:
            return self.base + self.slope * position

        def get_forecast(self, steps: int) -> object:
            class _Result:
                pass
            result = _Result()
            result.predicted_mean = np.array(  # type: ignore[attr-defined]
                [self._level(self.anchor + 1 + offset) for offset in range(steps)]
            )
            return result

        def append(self, endog: np.ndarray, *, refit: bool) -> "AnnualizationFormulaTests._LinearFakeFitted":
            return AnnualizationFormulaTests._LinearFakeFitted(self.base, self.slope, self.anchor + len(endog))

    def test_pi_h_is_1200_over_h_times_slope_times_h_on_every_horizon(self) -> None:
        for horizon in (1, 3, 6, 12):
            fold = _build_fold(horizon=horizon)
            n = len(fold.month_ends)
            slope = 0.002  # a fixed monthly log-growth rate
            base = 4.0
            cpi_level = pd.Series(np.exp([base + slope * p for p in range(n)]), index=range(n))
            cpi_known_at = _build_cpi_known_at(fold)
            train_end_position = fold.train_positions[-1]
            fake = self._LinearFakeFitted(base, slope, anchor=train_end_position)
            model = SARIMABenchmark(
                fold=fold, horizon=horizon, model=fake,
                cpi_level=cpi_level.to_numpy(dtype=float),
                cpi_known_at=tuple(pd.Timestamp(value) for value in cpi_known_at),
                seed=0,
            )
            expected = (1200.0 / horizon) * (slope * horizon)
            for forecast in model.predict():
                self.assertAlmostEqual(forecast.value, expected, places=8)


class AssertFitIsStableTests(unittest.TestCase):
    """Unit tests for the convergence/root check directly: deterministic, no optimizer flakiness."""

    class _FakeFitted:
        def __init__(self, converged: bool, arroots: list[complex], maroots: list[complex]) -> None:
            self.mle_retvals = {"converged": converged}
            self.arroots = np.asarray(arroots)
            self.maroots = np.asarray(maroots)

    def test_rejects_a_non_converged_fit(self) -> None:
        fake = self._FakeFitted(converged=False, arroots=[2.0], maroots=[])
        with self.assertRaises(ContractViolation):
            _assert_fit_is_stable(fake, _build_fold(), HORIZON)

    def test_rejects_an_ar_root_inside_the_unit_circle(self) -> None:
        fake = self._FakeFitted(converged=True, arroots=[0.5], maroots=[])
        with self.assertRaises(ContractViolation):
            _assert_fit_is_stable(fake, _build_fold(), HORIZON)

    def test_rejects_an_ma_root_on_the_unit_circle(self) -> None:
        fake = self._FakeFitted(converged=True, arroots=[2.0], maroots=[1.0 + 0.0j])
        with self.assertRaises(ContractViolation):
            _assert_fit_is_stable(fake, _build_fold(), HORIZON)

    def test_accepts_a_converged_stable_invertible_fit(self) -> None:
        fake = self._FakeFitted(converged=True, arroots=[2.0], maroots=[1.5])
        _assert_fit_is_stable(fake, _build_fold(), HORIZON)  # must not raise

    def test_accepts_empty_root_arrays(self) -> None:
        """order=(0, d, 0) has no AR/MA roots at all; an empty array is vacuously stable."""
        fake = self._FakeFitted(converged=True, arroots=[], maroots=[])
        _assert_fit_is_stable(fake, _build_fold(), HORIZON)  # must not raise


class AiccOrderSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fold = _build_fold()
        self.cpi_level = _build_cpi_level(self.fold)
        self.cpi_known_at = _build_cpi_known_at(self.fold)

    def test_candidate_grid_has_72_entries_and_a_fixed_order(self) -> None:
        orders = iter_aicc_candidate_orders()
        self.assertEqual(len(orders), 72)
        self.assertEqual(len(set(orders)), 72)
        for order, seasonal_order in orders:
            p, d, q = order
            seasonal_p, seasonal_d, seasonal_q, period = seasonal_order
            self.assertEqual(d, 1)
            self.assertIn(p, (0, 1, 2))
            self.assertIn(q, (0, 1, 2))
            self.assertIn(seasonal_p, (0, 1))
            self.assertIn(seasonal_q, (0, 1))
            self.assertIn(seasonal_d, (0, 1))
            self.assertEqual(period, 12)
        # Deterministic: calling twice yields the identical sequence, the tie-break's own order.
        self.assertEqual(orders, iter_aicc_candidate_orders())

    def test_tie_break_order_matches_the_registered_family(self) -> None:
        """M4 (HTM3 review of PR #217): an exact AICc tie must pick the same order this module's
        own registered family (abacus_core.tuning.benchmarks.S4_SEARCH) would pick, so the two
        S4 implementations agree on every tie, not just on the usual case where AICc breaks it.
        """
        orders = iter_aicc_candidate_orders()
        self.assertEqual(list(orders), sorted(orders, key=lambda pair: order_key(*pair)))

    def test_picks_the_minimum_aicc_candidate(self) -> None:
        candidates = (
            ((1, 1, 0), (0, 0, 0, 0)),
            ((2, 1, 1), (0, 0, 0, 0)),
        )
        found = select_order_by_aicc(
            self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
            candidate_orders=candidates, method_ladder=("lbfgs",),
            fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
        )
        benchmark, order, aicc, attempts = found.benchmark, found.order, found.aicc, found.attempts
        direct_aiccs = {}
        for candidate_order, candidate_seasonal in candidates:
            fit = SARIMABenchmark.fit(
                self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
                order=candidate_order, seasonal_order=candidate_seasonal, method="lbfgs",
            )
            direct_aiccs[candidate_order] = float(fit.model.aicc)
        expected_order = min(direct_aiccs, key=lambda key: direct_aiccs[key])
        self.assertEqual(order, expected_order)
        self.assertAlmostEqual(aicc, direct_aiccs[expected_order])
        self.assertEqual(benchmark.model.aicc, aicc)
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(attempt.converged for attempt in attempts))

    def test_tries_the_method_ladder_in_order_and_stops_at_first_success(self) -> None:
        calls: list[str] = []
        real_fit = SARIMABenchmark.fit.__func__

        def fake_fit(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                     seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            calls.append(method)
            if method == "lbfgs":
                raise ContractViolation("forced lbfgs failure")
            return real_fit(cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                            order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter)

        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(fake_fit)):
            attempts = select_order_by_aicc(
                self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
                candidate_orders=(((1, 1, 0), (0, 0, 0, 0)),),
                method_ladder=("lbfgs", "nm", "powell"),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            ).attempts
        self.assertEqual(calls, ["lbfgs", "nm"])
        self.assertEqual([a.method for a in attempts], ["lbfgs", "nm"])
        self.assertFalse(attempts[0].converged)
        self.assertTrue(attempts[1].converged)

    def test_falls_back_to_the_airline_order_when_every_order_fails(self) -> None:
        def always_fails(cls, *args, **kwargs):
            raise ContractViolation("forced failure for every order and method")

        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(always_fails)):
            with self.assertRaises(ContractViolation):
                # The fallback fit itself also goes through the patched (failing) fit,
                # so this proves the fallback path is actually exercised, not skipped.
                select_order_by_aicc(
                    self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
                    candidate_orders=(((1, 1, 0), (0, 0, 0, 0)),),
                    method_ladder=("lbfgs",),
                                    fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
)

    def test_fallback_order_is_used_when_every_searched_order_fails(self) -> None:
        real_fit = SARIMABenchmark.fit.__func__

        def fake_fit(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                     seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            if order == (9, 1, 9):  # the one searched candidate always fails
                raise ContractViolation("forced failure")
            return real_fit(cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                            order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter)

        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(fake_fit)):
            found = select_order_by_aicc(
                self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
                candidate_orders=(((9, 1, 9), (0, 0, 0, 0)),),
                method_ladder=("lbfgs",),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            )
        benchmark, order, seasonal_order = found.benchmark, found.order, found.seasonal_order
        aicc, attempts = found.aicc, found.attempts
        self.assertEqual((order, seasonal_order), (TEST_ORDER, TEST_SEASONAL_ORDER))
        self.assertEqual(attempts[-1].method, "fallback")
        self.assertTrue(attempts[-1].converged)
        self.assertTrue(np.isfinite(aicc))
        self.assertEqual(len(benchmark.predict()), len(self.fold.test_positions))


class FitWithLadderFallbackTests(unittest.TestCase):
    def test_a_failed_order_walks_the_same_ladder_on_the_fallback(self) -> None:
        calls: list[tuple[object, object, object]] = []
        real_fit = SARIMABenchmark.fit.__func__

        def fake_fit(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                     seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            calls.append((order, method, maxiter))
            if order == (9, 1, 9):
                raise ContractViolation("forced failure")
            if method != "lbfgs":
                raise ContractViolation("fallback must stop at the first stable rung")
            return real_fit(
                cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter,
            )

        fold = _build_fold()
        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(fake_fit)):
            _benchmark, fell_back, attempts = fit_with_ladder(
                fold, HORIZON, _build_cpi_level(fold), _build_cpi_known_at(fold),
                order=(9, 1, 9), seasonal_order=(0, 0, 0, 0),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            )
        self.assertTrue(fell_back)
        self.assertEqual(
            [(order, method) for order, method, _maxiter in calls],
            [((9, 1, 9), "lbfgs"), ((9, 1, 9), "nm"), ((9, 1, 9), "powell"), (TEST_ORDER, "lbfgs")],
        )
        self.assertEqual(calls[-1][2], AICC_METHOD_MAXITER["lbfgs"])
        self.assertEqual(attempts[-1].method, "fallback")
        self.assertTrue(attempts[-1].converged)

    def test_the_fallback_order_does_not_fall_back_to_itself(self) -> None:
        def always_fails(cls, *args, **kwargs):
            raise ContractViolation("forced failure")

        fold = _build_fold()
        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(always_fails)):
            with self.assertRaises(ContractViolation) as raised:
                fit_with_ladder(
                    fold, HORIZON, _build_cpi_level(fold), _build_cpi_known_at(fold),
                    order=TEST_ORDER, seasonal_order=TEST_SEASONAL_ORDER,
                    fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
                    method_ladder=("lbfgs",),
                )
        self.assertIn("requested order is the fallback", str(raised.exception))


class AiccMethodMaxiterTests(unittest.TestCase):
    def test_select_order_by_aicc_applies_the_registered_policy_per_method(self) -> None:
        """C2 (HTM3 review of PR #217): select_order_by_aicc must use the same C.5 iteration
        caps as abacus_core.tuning.benchmarks, not statsmodels' own default maxiter.
        """
        seen = {}
        real_fit = SARIMABenchmark.fit.__func__

        def fake_fit(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                     seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            if method is not None:
                seen[method] = maxiter
            if method in ("lbfgs", "nm"):
                raise ContractViolation(f"forced {method} failure")
            return real_fit(cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                            order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter)

        fold = _build_fold()
        cpi_level = _build_cpi_level(fold)
        cpi_known_at = _build_cpi_known_at(fold)
        with unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(fake_fit)):
            select_order_by_aicc(
                fold, HORIZON, cpi_level, cpi_known_at, seed=0,
                candidate_orders=(((1, 1, 0), (0, 0, 0, 0)),),
                method_ladder=AICC_METHOD_LADDER,
                            fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
)
        self.assertEqual(seen, AICC_METHOD_MAXITER)


class _Override:
    """A real fitted result with some attributes replaced; everything else reads through."""

    def __init__(self, fitted: object, **overrides: object) -> None:
        self._fitted = fitted
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> object:
        return getattr(self._fitted, name)


def _nan_forecast(steps: int) -> SimpleNamespace:
    return SimpleNamespace(predicted_mean=np.full(steps, np.nan))


def _patch_fits(orders: set[tuple[int, int, int]], **overrides: object):
    """Patch statsmodels' own ``SARIMAX.fit``, below every ladder, for the named orders."""
    real = sarima_baseline.SARIMAX.fit

    def fit(model_self, *args, **kwargs):
        fitted = real(model_self, *args, **kwargs)
        return _Override(fitted, **overrides) if tuple(model_self.order) in orders else fitted

    return unittest.mock.patch.object(sarima_baseline.SARIMAX, "fit", fit)


class LadderAcceptanceTests(unittest.TestCase):
    """C.5 (DU-009): accept only convergence, stable roots and finite forecasts, at every stage."""

    def setUp(self) -> None:
        self.fold = _build_fold()
        self.cpi_level = _build_cpi_level(self.fold)
        self.cpi_known_at = _build_cpi_known_at(self.fold)

    def test_a_stable_fit_with_a_non_finite_forecast_is_refused(self) -> None:
        with _patch_fits({TEST_ORDER}, get_forecast=_nan_forecast):
            with self.assertRaises(ContractViolation) as raised:
                SARIMABenchmark.fit(
                    self.fold, HORIZON, self.cpi_level, self.cpi_known_at,
                    order=TEST_ORDER, seasonal_order=TEST_SEASONAL_ORDER, method="lbfgs",
                )
        self.assertIn("forecast is not finite", str(raised.exception))

    def test_a_fixed_order_with_a_non_finite_forecast_falls_back_on_the_test_stage(self) -> None:
        with _patch_fits({(2, 1, 1)}, get_forecast=_nan_forecast):
            benchmark, fell_back, attempts = fit_with_ladder(
                self.fold, HORIZON, self.cpi_level, self.cpi_known_at,
                order=(2, 1, 1), seasonal_order=(0, 0, 0, 0),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            )
        self.assertTrue(fell_back)
        self.assertEqual(benchmark.model.model.order, TEST_ORDER)
        self.assertEqual(
            [a.converged for a in attempts if a.order == (2, 1, 1)], [False, False, False],
        )

    def test_a_fixed_order_with_a_nan_aicc_is_accepted(self) -> None:
        """A NaN AICc makes an order unrankable, not unusable: C.5 does not list it."""
        with _patch_fits({(2, 1, 1)}, aicc=float("nan")):
            benchmark, fell_back, _attempts = fit_with_ladder(
                self.fold, HORIZON, self.cpi_level, self.cpi_known_at,
                order=(2, 1, 1), seasonal_order=(0, 0, 0, 0),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            )
        self.assertFalse(fell_back)
        self.assertEqual(benchmark.model.model.order, (2, 1, 1))


class AiccRankingExclusionTests(unittest.TestCase):
    """S4 ranks finite AICc only; a NaN AICc never wins by comparing false against everything."""

    def setUp(self) -> None:
        self.fold = _build_fold()
        self.cpi_level = _build_cpi_level(self.fold)
        self.cpi_known_at = _build_cpi_known_at(self.fold)

    def search(self, candidates):
        return select_order_by_aicc(
            self.fold, HORIZON, self.cpi_level, self.cpi_known_at, seed=0,
            candidate_orders=candidates, method_ladder=("lbfgs",),
            fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
        )

    def test_a_nan_aicc_first_order_does_not_win(self) -> None:
        with _patch_fits({(1, 1, 0)}, aicc=float("nan")):
            found = self.search((((1, 1, 0), (0, 0, 0, 0)), ((2, 1, 1), (0, 0, 0, 0))))
        self.assertEqual(found.order, (2, 1, 1))
        self.assertTrue(np.isfinite(found.aicc))
        nan_record = found.candidates[0]
        self.assertEqual(nan_record.order, (1, 1, 0))
        self.assertFalse(nan_record.admissible)
        self.assertNotIn("fallback", [a.method for a in found.attempts])

    def test_every_order_with_a_nan_aicc_runs_the_airline_fallback(self) -> None:
        with _patch_fits({(2, 1, 1)}, aicc=float("nan")):
            found = self.search((((2, 1, 1), (0, 0, 0, 0)),))
        self.assertEqual((found.order, found.seasonal_order), (TEST_ORDER, TEST_SEASONAL_ORDER))
        self.assertEqual(found.attempts[-1].method, "fallback")
        self.assertTrue(found.attempts[-1].converged)


class OneLadderTests(unittest.TestCase):
    """Every rung loop is ``_walk_ladder``: the S4 search per order, and its fallback."""

    def test_select_order_by_aicc_walks_every_order_and_the_fallback_through_the_one_ladder(self) -> None:
        walked: list[tuple[int, int, int]] = []
        real_walk = sarima_baseline._walk_ladder

        def spy(*args, **kwargs):
            walked.append(kwargs["order"])
            return real_walk(*args, **kwargs)

        real_fit = SARIMABenchmark.fit.__func__

        def fake_fit(cls, fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
                     seasonal_order=DEFAULT_SEASONAL_ORDER, method=None, maxiter=None):
            if order == (9, 1, 9):
                raise ContractViolation("forced failure")
            return real_fit(cls, fold, horizon, cpi_level, cpi_known_at, seed=seed,
                            order=order, seasonal_order=seasonal_order, method=method, maxiter=maxiter)

        fold = _build_fold()
        with unittest.mock.patch.object(sarima_baseline, "_walk_ladder", spy), \
                unittest.mock.patch.object(SARIMABenchmark, "fit", classmethod(fake_fit)):
            select_order_by_aicc(
                fold, HORIZON, _build_cpi_level(fold), _build_cpi_known_at(fold), seed=0,
                candidate_orders=(((1, 1, 0), (0, 0, 0, 0)),), method_ladder=("lbfgs",),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            )
            select_order_by_aicc(
                fold, HORIZON, _build_cpi_level(fold), _build_cpi_known_at(fold), seed=0,
                candidate_orders=(((9, 1, 9), (0, 0, 0, 0)),), method_ladder=("lbfgs",),
                fallback_order=TEST_ORDER, fallback_seasonal_order=TEST_SEASONAL_ORDER,
            )
        self.assertEqual(walked, [(1, 1, 0), (9, 1, 9), TEST_ORDER])


if __name__ == "__main__":
    unittest.main()
