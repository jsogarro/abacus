"""Tests for src/abacus_core/inference.py: Task 6b.2.1's numeric core.

Covers the Bartlett long-run variance and its calendar-pair rule, the registered
bandwidth, the three pairwise statistics (Giacomini-White, Diebold-Mariano with
the Harvey-Leybourne-Newbold correction, Clark-West) and the degenerate samples
they refuse, then the public ``compare``/``gating_verdict`` contract: numerical
edge cases, per-pair invariance, alignment refusals, scoreability and the MASE
binding, the effective sample size, the fixed dispatch, the h=6 gate truth table
and the descriptive h=12 status, the month-start/month-end origin convention,
and finally the panel adapter: its projection,
its scope and period checks, the union of the two MASE references and the
provenance it stamps. Every expectation is recomputed from the
definition inside the test -- exact rationals where the arithmetic is exact, an
independent pair-sum loop otherwise -- never taken from the function under test.
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import unittest
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Final
from unittest import mock

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from abacus_core import inference, timing

_REL_TOL: Final[float] = 1e-12
_MODEL_ID: Final[str] = "stgnn"
_ORIGINS_PER_FOLD: Final[int] = 36
#: Disjoint, contiguous 36-month windows: no monthly origin sits under two folds
#: and the paired calendar runs 2015-01..2023-12 without a gap.
_FOLD_STARTS: Final[tuple[tuple[int, str], ...]] = (
    (0, "2015-01-01"),
    (1, "2018-01-01"),
    (2, "2021-01-01"),
)

# --------------------------------------------------------------------------- #
# Independent references
# --------------------------------------------------------------------------- #


def _reference_bandwidth(n_obs: int, horizon: int) -> int:
    """``max(h-1, floor(4*(T/100)**(2/9)))`` recomputed from the registered rule."""
    growth = math.floor(4.0 * math.pow(n_obs / 100.0, 2.0 / 9.0))
    return max(horizon - 1, growth)


def _pair_sums(
    values: NDArray[np.float64], lags: int, positions: Sequence[int] | None = None,
) -> list[float]:
    """Observed-pair autocovariance sums ``sum g_s * g_{s-lag}`` for lag 0..lags.

    ``positions`` gives each observation's calendar position; a pair contributes
    only when the two observations are exactly ``lag`` calendar months apart, so
    a gap removes pairs rather than shifting them together. Lag 0 pairs each
    observation with itself -- the ``right > left`` scan cannot express that
    pair, so the variance is summed on its own.
    """
    n_obs = int(values.size)
    offsets = list(range(n_obs)) if positions is None else [int(position) for position in positions]
    centred = values - float(values.mean())
    sums: list[float] = [sum(float(value) * float(value) for value in centred)]
    for lag in range(1, lags + 1):
        total = 0.0
        for left in range(n_obs):
            for right in range(left + 1, n_obs):
                if offsets[right] - offsets[left] == lag:
                    total += float(centred[left]) * float(centred[right])
        sums.append(total)
    return sums


def _lrv_from_sums(
    sums: Sequence[float], lags: int, n_obs: int, *, overlap_lags: int = 0,
) -> float:
    """``gamma_0 + 2*sum_j w_j gamma_j`` with every gamma over ``T``.

    ``w_j = 1`` on lags ``1 .. overlap_lags``, Bartlett ``1 - j/(L+1)`` after.
    """
    omega = sums[0] / n_obs
    for lag in range(1, lags + 1):
        weight = 1.0 if lag <= overlap_lags else (1.0 - lag / (lags + 1))
        omega += 2.0 * weight * (sums[lag] / n_obs)
    return omega


def _reference_lrv(
    values: NDArray[np.float64],
    lags: int,
    positions: Sequence[int] | None = None,
    *,
    overlap_lags: int = 0,
) -> float:
    """The definitional HAC LRV: 1/T autocovariances over calendar-distance pairs."""
    return _lrv_from_sums(
        _pair_sums(values, lags, positions), lags, int(values.size), overlap_lags=overlap_lags,
    )


def _reference_z(
    values: NDArray[np.float64], horizon: int, positions: Sequence[int] | None = None,
) -> float:
    """``mean(values) / sqrt(Omega/T)`` with the reference LRV and bandwidth."""
    lags = _reference_bandwidth(int(values.size), horizon)
    omega = _reference_lrv(values, lags, positions, overlap_lags=max(horizon - 1, 0))
    return float(values.mean()) / math.sqrt(omega / float(values.size))


def _uncentred_lrv(values: NDArray[np.float64], lags: int) -> float:
    """The same estimator WITHOUT mean subtraction -- what a non-centring bug returns."""
    n_obs = int(values.size)
    omega = float(np.dot(values, values)) / n_obs
    for lag in range(1, lags + 1):
        omega += 2.0 * (1.0 - lag / (lags + 1)) * (float(np.dot(values[lag:], values[:-lag])) / n_obs)
    return omega


def _rational_gamma(values: Sequence[int], lag: int) -> Fraction:
    """``(1/T) * sum_s g_s * g_{s+lag}`` on the mean-centred series, in exact rationals."""
    total = len(values)
    mean = Fraction(sum(values), total)
    centred = [Fraction(value) - mean for value in values]
    return sum(centred[index] * centred[index + lag] for index in range(total - lag)) / total


def _rational_lrv(values: Sequence[int], lags: int, *, t_minus_j: bool = False) -> Fraction:
    """The Bartlett LRV in exact rationals, optionally with the ``1/(T-j)`` normalisation."""
    total = len(values)
    mean = Fraction(sum(values), total)
    centred = [Fraction(value) - mean for value in values]
    omega = Fraction(0)
    for lag in range(lags + 1):
        products = sum(centred[index] * centred[index + lag] for index in range(total - lag))
        denominator = total - lag if t_minus_j and lag > 0 else total
        gamma = products / denominator
        omega += gamma if lag == 0 else 2 * (1 - Fraction(lag, lags + 1)) * gamma
    return omega


# --------------------------------------------------------------------------- #
# Frame builders (targets identical across members at every shared key)
# --------------------------------------------------------------------------- #


def _base_design(horizon: int) -> pd.DataFrame:
    """The required-origins frame: three disjoint 36-month windows, month-start keys."""
    blocks = [
        pd.DataFrame({
            "fold_id": fold_id,
            "h": horizon,
            "origin": pd.date_range(start, periods=_ORIGINS_PER_FOLD, freq="MS"),
        })
        for fold_id, start in _FOLD_STARTS
    ]
    base = pd.concat(blocks, ignore_index=True)
    positions = np.arange(len(base), dtype=np.float64)
    base["target_value"] = 2.0 + np.sin(positions / 3.0) + 0.05 * positions
    return base


def _forecast_frame(base: pd.DataFrame, forecast: NDArray[np.float64]) -> pd.DataFrame:
    """One member frame: a copy of the shared target columns plus its own forecast."""
    frame = base.copy()
    frame["forecast"] = np.asarray(forecast, dtype=np.float64)
    return frame


def _as_values(values: NDArray[np.float64] | float, length: int) -> NDArray[np.float64]:
    """Broadcast a scalar to ``length`` rows, or check a supplied array's length."""
    if isinstance(values, (int, float)):
        return np.full(length, float(values), dtype=np.float64)
    array = np.asarray(values, dtype=np.float64)
    if array.size != length:
        raise ValueError(f"expected {length} values; got {array.size}")
    return array


def _denominators(horizon: int, *, offset: float) -> dict[tuple[int, int], float]:
    """Finite, strictly positive MASE denominators for every fold in the design."""
    return {(fold_id, horizon): 1.0 + offset * fold_id for fold_id, _ in _FOLD_STARTS}


def _design(
    horizon: int, benchmarks: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
    """A complete non-degenerate ``compare`` input; the model's errors are the smaller."""
    base = _base_design(horizon)
    target = base["target_value"].to_numpy(dtype=np.float64)
    positions = np.arange(len(base), dtype=np.float64)
    frames = {_MODEL_ID: _forecast_frame(base, target + 0.4 * np.sin(positions / 8.0))}
    for offset, benchmark_id in enumerate(benchmarks):
        frames[benchmark_id] = _forecast_frame(
            base, target + 0.9 * np.sin(positions / 8.0 + 1.1 + 0.2 * offset),
        )
    required = base.loc[:, ["fold_id", "h", "origin"]].copy()
    return frames, required, _denominators(horizon, offset=0.5)


def _panel(
    horizon: int,
    *,
    targets: NDArray[np.float64] | float,
    model_forecast: NDArray[np.float64] | float,
    benchmark_forecast: NDArray[np.float64] | float,
    benchmark: str,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
    """A ``compare`` input whose target and forecasts are supplied row by row."""
    base = _base_design(horizon)
    rows = len(base)
    base["target_value"] = _as_values(targets, rows)
    required = base.loc[:, ["fold_id", "h", "origin"]].copy()
    frames = {
        _MODEL_ID: _forecast_frame(base, _as_values(model_forecast, rows)),
        benchmark: _forecast_frame(base, _as_values(benchmark_forecast, rows)),
    }
    return frames, required, _denominators(horizon, offset=0.0)


def _battery(
    frames: dict[str, pd.DataFrame],
    required: pd.DataFrame,
    denominators: dict[tuple[int, int], float],
    *,
    benchmarks: Sequence[str],
    horizon: int,
    period: str = "test",
    case: str = "baseline",
    arm: str = "full",
) -> inference.BatteryReport:
    """``compare`` over one design, with the fixed scope every test here uses."""
    return inference.compare(
        frames,
        model_id=_MODEL_ID,
        benchmarks=benchmarks,
        horizon=horizon,
        mase_denominators=denominators,
        required_origins=required,
        period=period,
        case=case,
        arm=arm,
    )


def _window(fold_id: int, horizon: int) -> pd.DataFrame:
    """One fold's 36 month-start keys, with a target and that target as forecast."""
    start = dict(_FOLD_STARTS)[fold_id]
    base = pd.DataFrame({
        "fold_id": fold_id,
        "h": horizon,
        "origin": pd.date_range(start, periods=_ORIGINS_PER_FOLD, freq="MS"),
    })
    positions = np.arange(_ORIGINS_PER_FOLD, dtype=np.float64)
    base["target_value"] = 2.0 + np.sin(positions / 3.0) + 0.05 * positions
    base["forecast"] = base["target_value"].to_numpy(dtype=np.float64)
    return base


def _replace_target(
    frame: pd.DataFrame, targets: NDArray[np.float64] | float,
) -> pd.DataFrame:
    """A copy of ``frame`` whose target column is replaced, row by row or broadcast."""
    replaced = frame.copy()
    replaced["target_value"] = _as_values(targets, len(replaced))
    return replaced


def _replace_frame(
    frames: dict[str, pd.DataFrame], member_id: str, frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """The same mapping with one member's frame replaced."""
    replaced = dict(frames)
    replaced[member_id] = frame
    return replaced


def _pair(
    report: inference.BatteryReport, benchmark_id: str,
) -> inference.PairReport:
    """One named pair out of a battery report."""
    matches = [pair for pair in report.pairs if pair.benchmark_id == benchmark_id]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one pair for {benchmark_id!r}; got {len(matches)}")
    return matches[0]


def _record(
    pair: inference.PairReport, statistic: str,
) -> inference.TestStatistic:
    """One named statistic out of a pair report."""
    matches = [record for record in pair.statistics if record.statistic == statistic]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one {statistic!r} record; got {len(matches)}")
    return matches[0]


def _mixture(count: int) -> NDArray[np.float64]:
    """A deterministic sum of incommensurate sines: periodic, never random."""
    index = np.arange(count, dtype=np.float64)
    return np.sin(index / 2.3) + 0.7 * np.cos(index / 3.7) + 0.3 * np.sin(index / 1.1)


def _rescaled(frames: dict[str, pd.DataFrame], factor: float) -> dict[str, pd.DataFrame]:
    """Every forecast and every target multiplied by one common positive factor."""
    return {
        member_id: frame.assign(
            target_value=frame["target_value"] * factor, forecast=frame["forecast"] * factor,
        )
        for member_id, frame in frames.items()
    }


def _with_key(frame: pd.DataFrame, index: int, column: str, value: object) -> pd.DataFrame:
    """A copy of ``frame`` with one cell of a key column replaced.

    The column is widened first when the replacement needs it, so the assignment
    never relies on pandas' deprecated in-place dtype coercion.
    """
    patched = frame.copy()
    if isinstance(value, str):
        patched[column] = patched[column].astype(object)
    elif value is None or (isinstance(value, float) and not value.is_integer()):
        patched[column] = patched[column].astype("float64")
    patched.loc[patched.index[index], column] = value
    return patched


def _with_row(
    frame: pd.DataFrame, *, fold_id: int, horizon: int, origin: str,
    target_value: float, forecast: float,
) -> pd.DataFrame:
    """A copy of ``frame`` with one extra row appended."""
    extra = pd.DataFrame({
        "fold_id": [fold_id],
        "h": [horizon],
        "origin": [pd.Timestamp(origin)],
        "target_value": [target_value],
        "forecast": [forecast],
    })
    return pd.concat([frame, extra], ignore_index=True)


def _fixed_errors(base: pd.DataFrame, error: float) -> NDArray[np.float64]:
    """Signed errors of magnitude ``error`` on every row, positive above a target of 1."""
    target = base["target_value"].to_numpy(dtype=np.float64)
    return np.where(target >= 1.0, error, -error)


def _strong_win_design(
    horizon: int, benchmarks: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
    """A design where the model wins both halves of the gate at any horizon.

    The benchmark's error is exactly 1.0 in magnitude and its sign alternates, so
    every fold's benchmark MASE is 1.0; the model's squared error is 0.04 on
    average, so its fold MAE is about 0.2 and the median MASE improves. The
    squared-loss differential is about -0.96 with almost no sampling variation,
    which makes the Giacomini-White rejection overwhelming rather than marginal.
    """
    base = _base_design(horizon)
    target = base["target_value"].to_numpy(dtype=np.float64)
    positions = np.arange(len(base), dtype=np.float64)
    differential = -0.96 + 0.02 * np.sin(positions / 5.0)
    benchmark_errors = np.where(np.arange(len(base)) % 2 == 0, 1.0, -1.0)
    model_errors = np.sqrt(benchmark_errors ** 2 + differential)
    frames = {_MODEL_ID: _forecast_frame(base, target - model_errors)}
    for benchmark_id in benchmarks:
        frames[benchmark_id] = _forecast_frame(base, target - benchmark_errors)
    return frames, base.loc[:, ["fold_id", "h", "origin"]].copy(), _denominators(horizon, offset=0.0)


def _fold_errors(base: pd.DataFrame, magnitudes: Sequence[float]) -> NDArray[np.float64]:
    """A positive error magnitude chosen per fold: ``magnitudes[fold_id]``."""
    folds = base["fold_id"].to_numpy()
    return np.asarray([magnitudes[int(fold)] for fold in folds], dtype=np.float64)


# --------------------------------------------------------------------------- #
# The numeric core
# --------------------------------------------------------------------------- #


class BartlettLrvTests(unittest.TestCase):
    """The finite reference the HAC battery stands on, pinned in exact rationals."""

    VALUES: Final[tuple[int, ...]] = (1, 2, 0, -1, 3, -2)

    # Kills the plan item that the LRV be validated only against itself: mean 1/2,
    # gamma_0 = 35/12, gamma_1 = -37/24, gamma_2 = 0 and Omega = 31/36.
    def test_moments_and_lrv_at_lag_two(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        self.assertEqual(_rational_gamma(self.VALUES, 0), Fraction(35, 12))
        self.assertEqual(_rational_gamma(self.VALUES, 1), Fraction(-37, 24))
        self.assertEqual(_rational_gamma(self.VALUES, 2), Fraction(0))
        self.assertEqual(_rational_lrv(self.VALUES, 2), Fraction(31, 36))
        for lags in (0, 1, 2):
            self.assertTrue(
                math.isclose(
                    inference._bartlett_lrv(values, lags),
                    float(_rational_lrv(self.VALUES, lags)),
                    rel_tol=_REL_TOL,
                ),
                f"lags={lags}",
            )

    # Kills the mutant that drops the zero-lag term or double-counts it.
    def test_zero_lags_is_the_variance(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        self.assertEqual(_rational_lrv(self.VALUES, 0), Fraction(35, 12))
        self.assertTrue(
            math.isclose(inference._bartlett_lrv(values, 0), float(Fraction(35, 12)), rel_tol=_REL_TOL)
        )

    # Kills the mutant that skips mean subtraction: a level shift must not move the
    # LRV, while the uncentred raw-moment estimator must differ from it.
    def test_centring_matters(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        shifted = values + 10.0
        centred_reference = float(_rational_lrv(self.VALUES, 2))
        uncentred = _uncentred_lrv(shifted, 2)
        self.assertFalse(math.isclose(centred_reference, uncentred, rel_tol=1e-6))
        self.assertTrue(math.isclose(inference._bartlett_lrv(shifted, 2), centred_reference, rel_tol=_REL_TOL))
        self.assertTrue(
            math.isclose(
                inference._bartlett_lrv(shifted, 2), inference._bartlett_lrv(values, 2), rel_tol=_REL_TOL,
            )
        )

    # Kills the 1/(T-j) mutant: that normalisation gives 9/20, not 31/36.
    def test_denominator_is_the_observed_count(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        observed = _rational_lrv(self.VALUES, 2)
        biased = _rational_lrv(self.VALUES, 2, t_minus_j=True)
        self.assertEqual(observed, Fraction(31, 36))
        self.assertEqual(biased, Fraction(9, 20))
        self.assertFalse(math.isclose(inference._bartlett_lrv(values, 2), float(biased), rel_tol=1e-6))
        self.assertTrue(math.isclose(inference._bartlett_lrv(values, 2), float(observed), rel_tol=_REL_TOL))

    # Kills the mutant that removes the argument guards and returns a number instead.
    def test_refuses_an_empty_series_or_a_negative_lag_count(self):
        with self.assertRaisesRegex(ValueError, "at least one observation"):
            inference._bartlett_lrv(np.empty(0, dtype=np.float64), 2)
        with self.assertRaisesRegex(ValueError, "lags >= 0"):
            inference._bartlett_lrv(np.asarray(self.VALUES, dtype=np.float64), -1)

    # Kills the mutant that Bartlett-tapers the known MA(h-1) lags: at L = h-1 = 2
    # those lags enter at weight 1, so Omega is 35/12 + 2*(-37/24) = -1/6, not 31/36.
    def test_overlap_lags_enter_at_weight_one(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        bartlett = inference._bartlett_lrv(values, 2)
        overlap = inference._bartlett_lrv(values, 2, overlap_lags=2)
        self.assertTrue(math.isclose(bartlett, 31 / 36, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(overlap, -1 / 6, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(inference._lag_weight(1, lags=2, overlap_lags=2), 1.0, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(inference._lag_weight(2, lags=2, overlap_lags=2), 1.0, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(inference._lag_weight(1, lags=5, overlap_lags=2), 1.0, rel_tol=_REL_TOL))
        self.assertTrue(
            math.isclose(inference._lag_weight(3, lags=5, overlap_lags=2), 1.0 - 3 / 6, rel_tol=_REL_TOL)
        )
        self.assertFalse(math.isclose(bartlett, overlap, rel_tol=1e-6))


class BandwidthTests(unittest.TestCase):
    """PR-16.4: a deterministic growing rule with an uncapped ``h-1`` floor."""

    # Kills the mutant that swaps the floor for a cap or drops the h-1 term.
    def test_pinned_values_over_horizons_and_samples(self):
        self.assertEqual(inference._bandwidth(6, 3), 2)
        self.assertEqual(inference._bandwidth(100, 1), 4)
        self.assertEqual(inference._bandwidth(1000, 12), 11)
        self.assertEqual(inference._bandwidth(2000, 6), 7)
        self.assertEqual(inference._bandwidth(180, 12), 11)

    # Kills the mutant that changes the exponent, the 4, the 100 or the floor.
    def test_matches_the_registered_formula_everywhere(self):
        for horizon in (1, 3, 6, 12):
            for n_obs in (1, 5, 6, 12, 40, 99, 100, 101, 180, 400, 999, 1000, 2000, 5000, 20000, 10**6):
                self.assertEqual(
                    inference._bandwidth(n_obs, horizon), _reference_bandwidth(n_obs, horizon),
                    f"n_obs={n_obs} h={horizon}",
                )

    # Kills the mutant that caps the bandwidth at h-1 or turns the floor into a ceiling.
    # At T=9000, h=12 the raw growth term is 10 and the registered floor is 11, so the
    # floor is what is returned; at T=15000 growth has passed it and wins outright.
    def test_floor_wins_below_the_crossing_and_growth_wins_above(self):
        self.assertEqual(_reference_bandwidth(600, 6), 5)
        self.assertEqual(_reference_bandwidth(700, 6), 6)
        self.assertEqual(inference._bandwidth(600, 6), 5)
        self.assertEqual(inference._bandwidth(700, 6), 6)

        growth_at_9000 = math.floor(4.0 * (9000 / 100.0) ** (2.0 / 9.0))
        self.assertEqual(growth_at_9000, 10)
        self.assertEqual(_reference_bandwidth(9000, 12), 11)
        self.assertGreater(_reference_bandwidth(9000, 12), growth_at_9000)
        self.assertEqual(inference._bandwidth(9000, 12), 11)

        growth_at_15000 = math.floor(4.0 * (15000 / 100.0) ** (2.0 / 9.0))
        self.assertEqual(growth_at_15000, 12)
        self.assertEqual(_reference_bandwidth(15000, 12), 12)
        self.assertEqual(inference._bandwidth(15000, 12), 12)
        self.assertGreater(_reference_bandwidth(15000, 12), _reference_bandwidth(9000, 12))

    # Kills the mutant that freezes the bandwidth once the floor is met.
    def test_growth_at_large_sample(self):
        self.assertEqual(inference._bandwidth(10**4, 1), 11)
        self.assertEqual(inference._bandwidth(10**6, 1), 30)
        self.assertGreater(inference._bandwidth(10**6, 1), inference._bandwidth(10**4, 1))
        previous = 0
        for n_obs in (100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200, 102400, 10**6):
            current = inference._bandwidth(n_obs, 1)
            self.assertGreaterEqual(current, previous)
            previous = current

    # PR-16.4: no sample size may return fewer than h-1 = 11 lags at h=12.
    def test_horizon_twelve_floor_is_never_undercut(self):
        self.assertGreaterEqual(inference._bandwidth(1000, 12), 11)
        for n_obs in (1, 2, 5, 50, 100, 500, 1000, 5000, 9000, 10000, 50000, 10**6):
            self.assertGreaterEqual(inference._bandwidth(n_obs, 12), 11)

    # Kills the mutant that accepts a negative count and returns a meaningless lag.
    def test_negative_sample_raises(self):
        with self.assertRaisesRegex(ValueError, "n_obs >= 0"):
            inference._bandwidth(-1, 3)


class CalendarGapTests(unittest.TestCase):
    """PR-14.3/D-094: a lag of j means j calendar months, not j surviving rows."""

    POSITIONS: Final[tuple[int, ...]] = (0, 1, 2, 4, 5)
    VALUES: Final[tuple[float, ...]] = (1.0, -2.0, 0.5, 3.0, -1.5)

    # Kills the mutant that compresses the surviving rows and calls them consecutive:
    # the calendar-pair lag-1 and lag-2 sums are computed by hand and must differ
    # from the naive compressed-row sums.
    def test_calendar_pairs_not_compressed_rows(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        positions = np.asarray(self.POSITIONS, dtype=np.int64)
        centred = values - float(values.mean())

        hand_lag_one = centred[0] * centred[1] + centred[1] * centred[2] + centred[3] * centred[4]
        hand_lag_two = centred[0] * centred[2] + centred[2] * centred[3]
        naive_lag_one = sum(centred[index] * centred[index + 1] for index in range(4))
        naive_lag_two = sum(centred[index] * centred[index + 2] for index in range(3))

        observed_sums = _pair_sums(values, 2, self.POSITIONS)
        compressed_sums = _pair_sums(values, 2)
        self.assertTrue(math.isclose(observed_sums[1], hand_lag_one, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(observed_sums[2], hand_lag_two, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(compressed_sums[1], naive_lag_one, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(compressed_sums[2], naive_lag_two, rel_tol=_REL_TOL))
        self.assertFalse(math.isclose(observed_sums[1], compressed_sums[1], rel_tol=1e-6))
        self.assertFalse(math.isclose(observed_sums[2], compressed_sums[2], rel_tol=1e-6))

        observed = _lrv_from_sums(observed_sums, 2, len(self.VALUES))
        compressed = _lrv_from_sums(compressed_sums, 2, len(self.VALUES))
        self.assertFalse(math.isclose(observed, compressed, rel_tol=1e-6))
        self.assertTrue(
            math.isclose(
                inference._bartlett_lrv(values, 2, calendar_positions=positions), observed, rel_tol=_REL_TOL,
            )
        )
        self.assertFalse(
            math.isclose(
                inference._bartlett_lrv(values, 2, calendar_positions=positions), compressed, rel_tol=1e-6,
            )
        )
        self.assertTrue(math.isclose(inference._bartlett_lrv(values, 2), compressed, rel_tol=_REL_TOL))

    # Kills the mutant that silently pairs a mis-sized or unsorted position vector.
    def test_refuses_misaligned_or_unsorted_calendar_positions(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "one calendar position per observation"):
            inference._bartlett_lrv(values, 2, calendar_positions=np.asarray((0, 1, 2, 4), dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "strictly ascending"):
            inference._bartlett_lrv(values, 2, calendar_positions=np.asarray((0, 1, 2, 4, 4), dtype=np.int64))


class GiacominiWhiteTests(unittest.TestCase):
    """PR-14.3: the primary test -- two-sided fixed-b, no HLN factor, own sample."""

    DIFFERENTIAL: Final[tuple[float, ...]] = tuple(
        -0.4 + 0.8 * math.sin(index / 2.0) + 0.3 * math.cos(index / 7.0) for index in range(40)
    )

    # Kills the mutant that reports a Wald statistic without a direction or uses a
    # one-sided tail: the signed z and the two-sided p must match the definition.
    def test_signed_statistic_and_two_sided_p_match_the_definition(self):
        values = np.asarray(self.DIFFERENTIAL, dtype=np.float64)
        record = inference._giacomini_white(values, horizon=3)
        self.assertEqual(record.status, "estimable")
        self.assertIsNone(record.reason)
        self.assertTrue(math.isclose(record.signed_statistic, _reference_z(values, 3), rel_tol=_REL_TOL))
        self.assertEqual(record.hac_lags, 3)
        self.assertIsNone(record.degrees_of_freedom)
        self.assertTrue(
            math.isclose(
                record.long_run_variance,
                _reference_lrv(
                    values, _reference_bandwidth(values.size, 3), overlap_lags=2,
                ),
                rel_tol=_REL_TOL,
            )
        )
        self.assertTrue(math.isclose(record.mean_differential, float(values.mean()), rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(record.mean_squared_loss_difference, float(values.mean()), rel_tol=_REL_TOL))
        expected_p = inference._fixed_b_pvalue(
            record.signed_statistic, n_obs=values.size, lags=record.hac_lags or 0, overlap_lags=2,
        )
        self.assertTrue(math.isclose(record.p_value, expected_p, rel_tol=_REL_TOL))
        normal_p = 2.0 * float(stats.norm.sf(abs(record.signed_statistic)))
        self.assertFalse(math.isclose(record.p_value, normal_p, rel_tol=1e-6))

    # Kills the mutant that loses the direction when the pair is swapped.
    def test_swapping_the_pair_negates_the_statistic_and_preserves_p(self):
        values = np.asarray(self.DIFFERENTIAL, dtype=np.float64)
        forward = inference._giacomini_white(values, horizon=3)
        reversed_pair = inference._giacomini_white(-values, horizon=3)
        self.assertTrue(
            math.isclose(reversed_pair.signed_statistic, -forward.signed_statistic, rel_tol=_REL_TOL)
        )
        self.assertTrue(math.isclose(reversed_pair.p_value, forward.p_value, rel_tol=_REL_TOL))
        self.assertLess(forward.signed_statistic * reversed_pair.signed_statistic, 0.0)

    # Kills the mutant that applies HLN's sqrt((T+1-2h+h(h-1)/T)/T) factor to GW.
    def test_no_hln_factor_in_the_primary_test(self):
        values = np.asarray(self.DIFFERENTIAL, dtype=np.float64)
        raw_z = _reference_z(values, 3)
        gw = inference._giacomini_white(values, horizon=3)
        dm = inference._diebold_mariano_hln(values, horizon=3)
        correction = math.sqrt((40 + 1 - 2 * 3 + 3 * 2 / 40) / 40)
        self.assertTrue(math.isclose(gw.signed_statistic, raw_z, rel_tol=_REL_TOL))
        self.assertIsNone(gw.degrees_of_freedom)
        self.assertTrue(math.isclose(dm.signed_statistic, correction * raw_z, rel_tol=_REL_TOL))
        self.assertFalse(math.isclose(correction, 1.0, rel_tol=1e-6))
        self.assertFalse(math.isclose(dm.signed_statistic, gw.signed_statistic, rel_tol=1e-6))

    # Kills the mutant that omits the record's own HAC metadata or its effective
    # sample: 108 paired origins at h=6 give L=5 (the floor, growth is 4) and n_eff 18.
    def test_record_carries_registered_hac_lags_and_effective_sample(self):
        frames, required, denominators = _design(6, ("matched_random_walk",))
        report = _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6)
        pair = report.pairs[0]
        record = pair.statistics[0]
        self.assertEqual(pair.paired_observations, 108)
        self.assertEqual(record.n_obs, 108)
        self.assertEqual(record.hac_lags, 5)
        self.assertEqual(_reference_bandwidth(108, 6), 5)
        self.assertEqual(record.n_eff, 18.0)
        self.assertTrue(math.isclose(record.n_eff, 108 / 6, rel_tol=_REL_TOL))
        self.assertEqual(record.status, "estimable")
        self.assertEqual(record.reference, "fixed_b_two_sided")
        self.assertGreater(record.long_run_variance, 0.0)

    # PR-15.5: h=12 is descriptive, so a diagnostic p-value is never called significant.
    def test_descriptive_horizon_reports_no_significance_claim(self):
        frames, required, denominators = _design(12, ("matched_random_walk",))
        report = _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=12)
        record = report.pairs[0].statistics[0]
        self.assertEqual(record.status, "estimable")
        self.assertEqual(record.hac_lags, 11)
        self.assertEqual(_reference_bandwidth(108, 12), 11)
        self.assertEqual(record.verdict, "descriptive")
        self.assertIsNone(record.significant)
        self.assertIsNotNone(record.p_value)


class DieboldMarianoHlnTests(unittest.TestCase):
    """PR-16.3: the small-sample correction, Student-t on T-1, no time compression."""

    VALUES: Final[tuple[int, ...]] = (1, 2, 0, -1, 3, -2)

    # Kills the mutant that skips the HLN factor or refers it to the normal or to
    # df=4 instead of Student t on T-1 = 5. Horizon 1 keeps overlap_lags=0, so the
    # six-point Bartlett pin (31/36) still applies; the factor is sqrt(5/6).
    def test_six_observations_at_horizon_one(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        record = inference._diebold_mariano_hln(values, horizon=1)
        correction = math.sqrt((6 + 1 - 2 * 1 + 1 * 0 / 6) / 6)
        self.assertTrue(math.isclose(correction, math.sqrt(5 / 6), rel_tol=_REL_TOL))
        raw_z = 0.5 / math.sqrt((31 / 36) / 6)
        expected = correction * raw_z
        self.assertEqual(record.status, "estimable")
        self.assertEqual(record.hac_lags, 2)
        self.assertEqual(record.degrees_of_freedom, 5.0)
        self.assertTrue(math.isclose(record.signed_statistic, expected, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(record.long_run_variance, 31 / 36, rel_tol=_REL_TOL))
        self.assertTrue(
            math.isclose(record.p_value, 2.0 * float(stats.t.sf(abs(expected), df=5)), rel_tol=_REL_TOL)
        )
        self.assertFalse(
            math.isclose(record.p_value, 2.0 * float(stats.norm.sf(abs(expected))), rel_tol=1e-6)
        )
        self.assertFalse(
            math.isclose(record.p_value, 2.0 * float(stats.t.sf(abs(expected), df=4)), rel_tol=1e-6)
        )

    # Kills the mutant that floors a non-positive Omega: full weight on a negative
    # gamma_1 makes the six-point series at h=3 refuse rather than report 31/36.
    def test_six_observations_at_horizon_three_refuses_nonpositive_omega(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        record = inference._diebold_mariano_hln(values, horizon=3)
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "nonpositive_long_run_variance")
        self.assertIsNone(record.signed_statistic)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.long_run_variance)

    # Kills the mutant that accepts T == h (the boundary is inclusive) or reports a
    # number for it: T=6 at h=6 refuses, while T=6 at h=1 above is estimable.
    def test_refuses_a_sample_no_longer_than_the_horizon(self):
        values = np.asarray(self.VALUES, dtype=np.float64)
        record = inference._diebold_mariano_hln(values, horizon=6)
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "too_few_observations_for_hln")
        self.assertIsNone(record.signed_statistic)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.degrees_of_freedom)
        short = np.asarray((1.0, -1.0, 0.5, 0.25), dtype=np.float64)
        self.assertEqual(
            inference._diebold_mariano_hln(short, horizon=6).reason, "too_few_observations_for_hln"
        )

    # Kills the mutant that compresses a gappy pair to fake an evenly spaced sample.
    def test_refuses_an_internal_calendar_gap(self):
        values = np.asarray(tuple(math.sin(index / 2.0) for index in range(10)), dtype=np.float64)
        gapped = inference._diebold_mariano_hln(
            values, horizon=3, calendar_positions=np.asarray((0, 1, 2, 3, 5, 6, 7, 8, 9, 10), dtype=np.int64),
        )
        self.assertEqual(gapped.status, "not_estimable")
        self.assertEqual(gapped.reason, "irregular_hln_sample")
        self.assertIsNone(gapped.p_value)
        consecutive = inference._diebold_mariano_hln(
            values, horizon=3, calendar_positions=np.arange(10, dtype=np.int64),
        )
        self.assertEqual(consecutive.status, "estimable")


class ClarkWestTests(unittest.TestCase):
    """PR-16.1/16.2: the adjusted-MSPE statistic, upper tail only."""

    TARGET: Final[tuple[float, ...]] = (1.0, 2.5, -0.5, 3.0, 1.5, 0.0, 2.0, -1.0, 1.25, 0.75, 2.25, 1.0)
    #: Small model errors (mean square 0.030625) against clearly larger benchmark
    #: errors (mean square 0.415417) on the same origins, so the model's forecast is
    #: materially the better one and the adjusted differential has a positive mean.
    MODEL_OFFSET: Final[tuple[float, ...]] = (0.10, -0.20, 0.30, 0.05, -0.15, 0.25, -0.10, 0.20, -0.05, 0.15, -0.25, 0.05)
    BENCHMARK_OFFSET: Final[tuple[float, ...]] = (0.60, -0.75, 0.85, 0.45, -0.55, 0.95, -0.35, 0.65, -0.45, 0.55, -0.85, 0.40)

    def _errors(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(target, model forecast, benchmark forecast)`` for the pinned panel."""
        target = np.asarray(self.TARGET, dtype=np.float64)
        model_forecast = target + np.asarray(self.MODEL_OFFSET, dtype=np.float64)
        benchmark_forecast = target + np.asarray(self.BENCHMARK_OFFSET, dtype=np.float64)
        return target, model_forecast, benchmark_forecast

    # Kills the mutant that drops the (f_A - f_B)**2 adjustment, that flips its sign,
    # or that reads the wrong tail: f and its HAC are formed independently and the
    # upper-tail p is pinned on a panel the model genuinely wins.
    def test_adjusted_differential_and_upper_tail_p_match_the_definition(self):
        target, model_forecast, benchmark_forecast = self._errors()
        error_model = target - model_forecast
        error_benchmark = target - benchmark_forecast
        adjusted = error_benchmark ** 2 - error_model ** 2 + (model_forecast - benchmark_forecast) ** 2

        # The panel is pinned: the model's mean squared error is the smaller one and
        # the adjustment is genuinely non-zero, so f has a positive mean.
        self.assertLess(float((error_model ** 2).mean()), float((error_benchmark ** 2).mean()))
        self.assertGreater(float(np.abs(model_forecast - benchmark_forecast).mean()), 0.0)
        self.assertGreater(float(adjusted.mean()), 0.0)

        record = inference._clark_west(target, model_forecast, benchmark_forecast, horizon=1)
        self.assertEqual(record.status, "estimable")
        self.assertIsNone(record.degrees_of_freedom)
        self.assertEqual(record.hac_lags, 2)
        self.assertGreater(record.signed_statistic, 0.0)
        self.assertLess(record.p_value, inference.ALPHA)
        self.assertTrue(math.isclose(record.signed_statistic, _reference_z(adjusted, 1), rel_tol=_REL_TOL))
        self.assertTrue(
            math.isclose(record.long_run_variance, _reference_lrv(adjusted, 2), rel_tol=_REL_TOL)
        )
        self.assertTrue(
            math.isclose(record.p_value, float(stats.norm.sf(record.signed_statistic)), rel_tol=_REL_TOL)
        )
        self.assertFalse(
            math.isclose(
                record.p_value, 2.0 * float(stats.norm.sf(abs(record.signed_statistic))), rel_tol=1e-6,
            )
        )
        self.assertTrue(math.isclose(record.mean_differential, float(adjusted.mean()), rel_tol=_REL_TOL))
        self.assertTrue(
            math.isclose(
                record.mean_squared_loss_difference,
                float((error_model ** 2 - error_benchmark ** 2).mean()),
                rel_tol=_REL_TOL,
            )
        )

    # Kills the mutant that makes CW a re-signed raw loss test: without the
    # adjustment the differential is exactly -d, so the statistic is minus the raw GW
    # z. It is NOT minus DM+HLN -- HLN's correction factor is not 1.
    def test_dropping_the_adjustment_reproduces_minus_the_raw_gw_statistic(self):
        target, model_forecast, benchmark_forecast = self._errors()
        error_model = target - model_forecast
        error_benchmark = target - benchmark_forecast
        unadjusted = error_benchmark ** 2 - error_model ** 2
        raw_z = _reference_z(unadjusted, 1)
        self.assertGreater(abs(raw_z), 1.0)

        gw = inference._giacomini_white(error_model ** 2 - error_benchmark ** 2, horizon=1)
        self.assertTrue(math.isclose(gw.signed_statistic, -raw_z, rel_tol=_REL_TOL))
        dm = inference._diebold_mariano_hln(unadjusted, horizon=1)
        self.assertFalse(math.isclose(dm.signed_statistic, -gw.signed_statistic, rel_tol=1e-6))
        self.assertTrue(
            math.isclose(dm.signed_statistic, math.sqrt((12 + 1 - 2 + 0) / 12) * raw_z, rel_tol=_REL_TOL)
        )

    # Kills the mutant that registers CW for XGBoost or a naive benchmark, or DM+HLN
    # for SARIMA, or that lets the dispatch drift from the benchmark registry.
    def test_dispatch_never_registers_cw_for_xgboost_or_naive_or_dm_for_sarima(self):
        for benchmark_id in ("xgboost", "matched_random_walk", "atkeson_ohanian", "seasonal_naive", "bridge"):
            self.assertNotIn("clark_west", inference.DISPATCH[benchmark_id])
        self.assertIn("diebold_mariano_hln", inference.DISPATCH["xgboost"])
        self.assertNotIn("diebold_mariano_hln", inference.DISPATCH["sarima"])
        self.assertIn("clark_west", inference.DISPATCH["sarima"])
        self.assertEqual(
            inference.mandatory_benchmarks(),
            ("matched_random_walk", "atkeson_ohanian", "seasonal_naive", "bridge", "sarima", "xgboost"),
        )
        # Every mandatory benchmark is dispatched, and the optional UC-SV entry is
        # the only one the registry's mandatory six do not name.
        self.assertEqual(set(inference.DISPATCH), set(inference.mandatory_benchmarks()) | {"uc_sv"})


class DegenerateSampleTests(unittest.TestCase):
    """A sample that cannot support a statistic refuses with a reason, never a number."""

    # Kills the mutant that reports a constant loss differential as significant: Omega
    # is exactly zero, so the pair refuses instead of inventing a p-value.
    def test_constant_differential_is_not_estimable(self):
        frames, required, denominators = _panel(
            6, targets=1.0, model_forecast=0.5, benchmark_forecast=2.0, benchmark="matched_random_walk",
        )
        report = _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6)
        pair = report.pairs[0]
        record = pair.statistics[0]
        self.assertEqual(record.statistic, "giacomini_white")
        self.assertEqual(pair.paired_observations, 108)
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "nonpositive_long_run_variance")
        self.assertIsNone(record.signed_statistic)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.long_run_variance)
        self.assertIsNone(record.hac_lags)
        self.assertIsNone(record.n_eff)
        self.assertEqual(record.verdict, "not_estimable")
        self.assertIsNone(record.significant)

    # Kills the mutant that turns two identical forecasts into a zero-difference
    # "win": d is identically zero and the LRV cannot be estimated.
    def test_identical_forecasts_are_not_estimable(self):
        frames, required, denominators = _panel(
            6, targets=1.5, model_forecast=1.0, benchmark_forecast=1.0, benchmark="matched_random_walk",
        )
        report = _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6)
        record = report.pairs[0].statistics[0]
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "nonpositive_long_run_variance")
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.signed_statistic)

    # Kills the mutant that accepts an LRV indistinguishable from zero at the
    # sample's own scale: a differential within 1e-9 of -1 is still degenerate.
    def test_near_constant_differential_reports_degenerate_variance(self):
        base = _base_design(6)
        positions = np.arange(len(base), dtype=np.float64)
        benchmark_forecast = 1.0 - np.sqrt(1.0 - 1e-9 * np.cos(positions / 10.0))
        frames, required, denominators = _panel(
            6, targets=1.0, model_forecast=1.0, benchmark_forecast=benchmark_forecast,
            benchmark="matched_random_walk",
        )
        report = _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6)
        record = report.pairs[0].statistics[0]
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "degenerate_variance")
        self.assertIsNone(record.p_value)

    # Kills the mutant that scores a zero-overlap pair as MASE 0.0 or as a statistic:
    # coverage stays visible, MASE is None and the refusal is named.
    def test_zero_overlap_pair_reports_zero_overlap_and_no_mase(self):
        base = _base_design(6)
        fold_zero = base.loc[base["fold_id"] == 0]
        fold_one = base.loc[base["fold_id"] == 1]
        frames = {
            _MODEL_ID: _forecast_frame(
                fold_zero, fold_zero["target_value"].to_numpy(dtype=np.float64) + 0.1,
            ),
            "matched_random_walk": _forecast_frame(
                fold_one, fold_one["target_value"].to_numpy(dtype=np.float64) + 0.3,
            ),
        }
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = _battery(
            frames, required, _denominators(6, offset=0.0), benchmarks=("matched_random_walk",), horizon=6,
        )
        pair = report.pairs[0]
        self.assertEqual(pair.paired_observations, 0)
        self.assertEqual(pair.model_covered, _ORIGINS_PER_FOLD)
        self.assertEqual(pair.benchmark_covered, _ORIGINS_PER_FOLD)
        self.assertIn("zero_overlap", pair.notes)
        self.assertIsNone(pair.model_mase_mean)
        self.assertIsNone(pair.model_mase_median)
        self.assertIsNone(pair.benchmark_mase_mean)
        self.assertIsNone(pair.benchmark_mase_median)
        self.assertIsNone(pair.model_own_mase_mean)
        self.assertIsNone(pair.benchmark_own_mase_mean)
        record = pair.statistics[0]
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "zero_overlap")
        self.assertEqual(record.n_obs, 0)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.n_eff)

    # Kills the mutant that emits nan/inf metadata or a p-value of exactly zero in
    # place of a refusal, across estimable and degenerate reports alike.
    def test_no_record_carries_a_non_finite_number_or_a_zero_p_value(self):
        reports = []
        for horizon in (6, 12):
            frames, required, denominators = _design(horizon, ("matched_random_walk", "sarima"))
            reports.append(
                _battery(
                    frames, required, denominators, benchmarks=("matched_random_walk", "sarima"), horizon=horizon,
                )
            )
        for targets, model_forecast, benchmark_forecast in ((1.0, 0.5, 2.0), (1.5, 1.0, 1.0)):
            frames, required, denominators = _panel(
                6, targets=targets, model_forecast=model_forecast,
                benchmark_forecast=benchmark_forecast, benchmark="matched_random_walk",
            )
            reports.append(
                _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6)
            )
        numeric_fields = (
            "signed_statistic", "p_value", "degrees_of_freedom", "mean_differential",
            "mean_squared_loss_difference", "long_run_variance", "n_eff",
        )
        for report in reports:
            for pair in report.pairs:
                for record in pair.statistics:
                    for name in numeric_fields:
                        value = getattr(record, name)
                        if value is not None:
                            self.assertTrue(
                                math.isfinite(value),
                                f"{record.statistic} h={record.horizon} {name}={value!r}",
                            )
                    if record.p_value is not None:
                        self.assertGreater(record.p_value, 0.0)
                        self.assertLessEqual(record.p_value, 1.0)


# --------------------------------------------------------------------------- #
# Numerical robustness and the public contract (second dispatch of Task 6b.2.1)
#
# These classes exercise the public ``compare``/``gating_verdict`` surface, not
# the private numeric core: frames share one base target, every fold owns a
# disjoint 36-month origin window and the MASE denominators are keyed
# ``(fold_id, horizon)`` with finite positive scales.
# --------------------------------------------------------------------------- #


class NumericalEdgeCaseTests(unittest.TestCase):
    """§5.1.7: a degenerate or overflowing sample refuses; a rescaling never decides."""

    # Kills the mutant that reports a constant nonzero differential as a number:
    # Omega is exactly zero, so the pair refuses instead of inventing a p-value.
    def test_constant_nonzero_differential_refuses_with_a_named_reason(self):
        values = np.full(108, -1.0, dtype=np.float64)
        record = inference._giacomini_white(values, horizon=6)
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "nonpositive_long_run_variance")
        self.assertIsNone(record.signed_statistic)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.long_run_variance)
        self.assertIsNone(record.hac_lags)

    # Kills the mutant that divides by a variance indistinguishable from zero: the
    # wobble is 1e-7 wide on a unit mean, so the LRV is far below the sample's own
    # scale and the record refuses rather than returning a huge z.
    def test_near_singular_long_run_variance_refuses_rather_than_inverting(self):
        positions = np.arange(108, dtype=np.float64)
        values = 1.0 + 1e-7 * np.cos(positions / 9.0)
        record = inference._giacomini_white(values, horizon=6)
        self.assertEqual(record.status, "not_estimable")
        self.assertEqual(record.reason, "degenerate_variance")
        self.assertIsNone(record.signed_statistic)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.long_run_variance)

    # Kills the mutant that lets an inf/nan from squaring reach a record: both the
    # raw differential and CW's adjusted one raise instead of reporting infinity.
    def test_squaring_an_overflowing_target_raises_rather_than_returning_infinity(self):
        huge = _replace_target(_window(0, 6), 1e200)
        frames = {
            _MODEL_ID: _forecast_frame(huge, np.zeros(len(huge), dtype=np.float64)),
            "matched_random_walk": _forecast_frame(huge, np.zeros(len(huge), dtype=np.float64)),
        }
        required = huge.loc[:, ["fold_id", "h", "origin"]].copy()
        target = np.full(12, 1e200, dtype=np.float64)
        zeros = np.zeros(12, dtype=np.float64)
        # The overflow is the point of the test, not an accident to be reported.
        with np.errstate(over="ignore", invalid="ignore"):
            with self.assertRaisesRegex(ValueError, "not finite"):
                _battery(
                    frames, required, _denominators(6, offset=0.0),
                    benchmarks=("matched_random_walk",), horizon=6,
                )
            with self.assertRaisesRegex(ValueError, "not finite"):
                inference._clark_west(target, zeros, zeros, horizon=1)

    # Kills the mutant that absorbs an overflowed value into the missingness
    # mask: plan §3.1 separates a declared missing forecast (NaN) from a
    # numerical failure, so an infinite target or forecast refuses -- naming the
    # column and the row -- instead of silently shrinking the pair sample.
    def test_an_infinite_target_or_forecast_raises(self):
        base = _base_design(6)
        rows = len(base)
        target = base["target_value"].to_numpy(dtype=np.float64)
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        denominators = _denominators(6, offset=0.0)
        position = 7
        zeros = np.zeros(rows, dtype=np.float64)
        halves = np.full(rows, 0.5, dtype=np.float64)

        def _compare(targets, model_forecast, benchmark_forecast):
            frames = {}
            for member_id, forecast in (
                (_MODEL_ID, model_forecast), ("matched_random_walk", benchmark_forecast),
            ):
                frame = _forecast_frame(base, forecast)
                frame["target_value"] = targets
                frames[member_id] = frame
            return _battery(
                frames, required, denominators,
                benchmarks=("matched_random_walk",), horizon=6,
            )

        infinite_target = target.copy()
        infinite_target[position] = np.inf
        with self.assertRaisesRegex(
            ValueError, r"column 'target_value' holds an infinite value at row 7",
        ):
            _compare(infinite_target, zeros, halves)

        positive_forecast = zeros.copy()
        positive_forecast[position] = np.inf
        with self.assertRaisesRegex(
            ValueError, r"column 'forecast' holds an infinite value at row 7",
        ):
            _compare(target, positive_forecast, halves)

        negative_forecast = halves.copy()
        negative_forecast[position] = -np.inf
        with self.assertRaisesRegex(
            ValueError, r"column 'forecast' holds an infinite value at row 7",
        ):
            _compare(target, zeros, negative_forecast)

    # Kills the mutant that scores a NaN as an observation, or that drops it from
    # the coverage counts: a NaN target is the declared "not scored" row, so it
    # leaves the pair arithmetic while the coverage still sees it.
    def test_a_nan_target_is_an_unscored_row_not_a_number(self):
        base = _base_design(6)
        rows = len(base)
        unscored = 5
        targets = base["target_value"].to_numpy(dtype=np.float64).copy()
        targets[:unscored] = np.nan
        base = _replace_target(base, targets)
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        frames = {
            _MODEL_ID: _forecast_frame(base, np.zeros(rows, dtype=np.float64)),
            "matched_random_walk": _forecast_frame(base, np.full(rows, 0.5, dtype=np.float64)),
        }
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.required_origins, rows)
        self.assertEqual(pair.paired_observations, rows - unscored)
        self.assertEqual(pair.model_covered, rows - unscored)
        self.assertEqual(pair.benchmark_covered, rows - unscored)
        self.assertEqual(pair.missing_model_keys, unscored)
        self.assertEqual(pair.missing_benchmark_keys, unscored)
        self.assertEqual(_record(pair, "giacomini_white").n_obs, rows - unscored)

        # A NaN row declared scored=True is the refusal: "not scored" is an
        # absent flag, never a silent skip inside the arithmetic.
        flagged = _forecast_frame(base, np.zeros(rows, dtype=np.float64)).assign(scored=True)
        with self.assertRaisesRegex(ValueError, "marked scored=True"):
            _battery(
                {_MODEL_ID: flagged, "matched_random_walk": flagged},
                required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            )

    # Kills the mutant that rounds an extreme tail to zero or to one: a z near -12
    # keeps a strictly positive, vanishingly small two-sided p.
    def test_extreme_tail_values_keep_a_strictly_positive_p(self):
        values = -1.0 + _mixture(108)
        record = inference._giacomini_white(values, horizon=1)
        self.assertEqual(record.status, "estimable")
        self.assertLess(record.signed_statistic, -5.0)
        self.assertGreater(record.signed_statistic, -30.0)
        self.assertGreater(record.p_value, 0.0)
        floor = 1.0 / (inference.FIXED_B_DRAWS + 1)
        self.assertTrue(math.isclose(record.p_value, floor, rel_tol=_REL_TOL))
        self.assertTrue(math.isfinite(record.signed_statistic))
        self.assertTrue(math.isfinite(record.p_value))
        expected_p = inference._fixed_b_pvalue(
            record.signed_statistic, n_obs=values.size, lags=record.hac_lags or 0, overlap_lags=0,
        )
        self.assertTrue(math.isclose(record.p_value, expected_p, rel_tol=_REL_TOL))

    # Kills the mutant that scales a statistic by the units it was measured in:
    # multiplying every forecast and target by one positive constant leaves the
    # dimensionless z, p and the MASE ratio unchanged.
    def test_common_positive_rescaling_leaves_the_statistics_unchanged(self):
        base = _base_design(6)
        count = len(base)
        mixture = _mixture(count)
        targets = 10.0 + mixture
        frames, required, denominators = _panel(
            6,
            targets=targets,
            model_forecast=targets + 0.30 * mixture[::-1],
            benchmark_forecast=targets + 0.80 * np.roll(mixture, 5),
            benchmark="matched_random_walk",
        )
        plain = _pair(
            _battery(
                frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        factor = 3.0
        scaled_denominators = {key: value * factor for key, value in denominators.items()}
        scaled = _pair(
            _battery(
                _rescaled(frames, factor), required, scaled_denominators,
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )

        self.assertEqual(plain.paired_observations, scaled.paired_observations)
        self.assertEqual(plain.sample_id, scaled.sample_id)
        self.assertEqual(
            [fold for fold, _ in plain.model_mase_per_fold],
            [fold for fold, _ in scaled.model_mase_per_fold],
        )
        for (fold, forward_value), (_, rescaled_value) in zip(
            plain.model_mase_per_fold, scaled.model_mase_per_fold,
        ):
            self.assertTrue(
                math.isclose(forward_value, rescaled_value, rel_tol=1e-9),
                f"fold {fold}: {forward_value!r} vs {rescaled_value!r}",
            )
        forward = _record(plain, "giacomini_white")
        rescaled = _record(scaled, "giacomini_white")
        self.assertEqual(forward.status, "estimable")
        self.assertEqual(rescaled.status, "estimable")
        self.assertTrue(
            math.isclose(forward.signed_statistic, rescaled.signed_statistic, rel_tol=1e-9),
            f"z {forward.signed_statistic!r} vs {rescaled.signed_statistic!r}",
        )
        self.assertTrue(
            math.isclose(forward.p_value, rescaled.p_value, rel_tol=1e-9),
            f"p {forward.p_value!r} vs {rescaled.p_value!r}",
        )
        self.assertEqual(forward.verdict, rescaled.verdict)


class PairwiseInvarianceTests(unittest.TestCase):
    """§5.1.8: each pair is intersected on its own, so nothing else can move it."""

    @staticmethod
    def _snapshot(pair: inference.PairReport) -> tuple[object, ...]:
        """Everything a pair must keep when unrelated inputs change."""
        return (
            pair.sample_id,
            pair.paired_observations,
            pair.model_covered,
            pair.benchmark_covered,
            pair.model_mase_mean,
            pair.model_mase_median,
            pair.benchmark_mase_mean,
            pair.benchmark_mase_median,
            pair.model_mase_per_fold,
            pair.benchmark_mase_per_fold,
            tuple(
                (record.statistic, record.status, record.signed_statistic, record.p_value, record.verdict)
                for record in pair.statistics
            ),
        )

    # Kills the mutant that relies on incoming row order: shuffling the rows and
    # resetting the index must leave the pair bit-for-bit identical.
    def test_shuffling_rows_and_resetting_the_index_changes_nothing(self):
        frames, required, denominators = _design(6, ("matched_random_walk", "sarima"))
        ordered = _battery(
            frames, required, denominators, benchmarks=("matched_random_walk", "sarima"), horizon=6,
        )
        rng = np.random.default_rng(20261119)
        shuffled = {}
        for member_id, frame in frames.items():
            order = rng.permutation(len(frame))
            shuffled[member_id] = frame.iloc[order].reset_index(drop=True)
        reordered = _battery(
            shuffled, required, denominators, benchmarks=("matched_random_walk", "sarima"), horizon=6,
        )
        for benchmark_id in ("matched_random_walk", "sarima"):
            self.assertEqual(
                self._snapshot(_pair(ordered, benchmark_id)),
                self._snapshot(_pair(reordered, benchmark_id)),
                benchmark_id,
            )

    # Kills the mutant that intersects a pair against every frame it was given
    # rather than against its own two members.
    def test_an_unrelated_badly_covered_model_leaves_the_pair_unchanged(self):
        frames, required, denominators = _design(6, ("matched_random_walk",))
        baseline = _pair(
            _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6),
            "matched_random_walk",
        )
        stray = _window(2, 6).head(3)
        contaminated = _replace_frame(frames, "seasonal_naive", _forecast_frame(stray, 0.0))
        repeated = _pair(
            _battery(
                contaminated, required, denominators, benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(self._snapshot(baseline), self._snapshot(repeated))

    # Kills the mutant that gives every benchmark the model's own scoreable set:
    # different missingness is per benchmark, and each pair keeps its own count.
    def test_different_missingness_per_benchmark(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        positions = np.arange(len(base), dtype=np.float64)
        model_frame = _forecast_frame(base, target + 0.4 * np.sin(positions / 8.0))
        full = _forecast_frame(base, target + 0.9 * np.sin(positions / 8.0 + 1.1))
        partial = _forecast_frame(base, target + 0.9 * np.sin(positions / 8.0 + 1.3))
        partial.loc[partial.index[:10], "forecast"] = np.nan
        frames = {
            _MODEL_ID: model_frame,
            "matched_random_walk": full,
            "atkeson_ohanian": partial,
        }
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = _battery(
            frames, required, _denominators(6, offset=0.0),
            benchmarks=("matched_random_walk", "atkeson_ohanian"), horizon=6,
        )
        complete = _pair(report, "matched_random_walk")
        gappy = _pair(report, "atkeson_ohanian")
        self.assertEqual(complete.paired_observations, 108)
        self.assertEqual(complete.benchmark_covered, 108)
        self.assertEqual(gappy.paired_observations, 98)
        self.assertEqual(gappy.benchmark_covered, 98)
        self.assertEqual(gappy.model_covered, 108)
        self.assertEqual(gappy.missing_benchmark_keys, 10)
        self.assertEqual(gappy.missing_model_keys, 0)
        self.assertNotEqual(complete.sample_id, gappy.sample_id)

    # Kills the mutant that counts only the rows some member happened to carry:
    # an origin no member carries is still a required origin, so it is missing.
    def test_an_origin_missing_from_every_model_still_counts_as_missing_coverage(self):
        base = _base_design(6)
        dropped = base.index[5]
        model_frame = _forecast_frame(base, 0.0).drop(index=dropped).reset_index(drop=True)
        benchmark_frame = _forecast_frame(base, 0.0).drop(index=dropped).reset_index(drop=True)
        frames = {_MODEL_ID: model_frame, "matched_random_walk": benchmark_frame}
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.required_origins, 108)
        self.assertEqual(pair.paired_observations, 107)
        self.assertEqual(pair.model_covered, 107)
        self.assertEqual(pair.benchmark_covered, 107)
        self.assertEqual(pair.missing_model_keys, 1)
        self.assertEqual(pair.missing_benchmark_keys, 1)
        self.assertEqual(pair.missing_fold_ids, (0,))
        self.assertIn("incomplete_folds:1", pair.notes)


class AlignmentRefusalTests(unittest.TestCase):
    """§5.1.9: malformed or contradictory input refuses with a named message."""

    @staticmethod
    def _frames(
        *,
        model: pd.DataFrame | None = None,
        benchmark: pd.DataFrame | None = None,
        benchmark_id: str = "matched_random_walk",
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
        """One-fold frames, so a single malformed row is unambiguous."""
        base = _window(0, 6)
        return (
            {
                _MODEL_ID: base if model is None else model,
                benchmark_id: base if benchmark is None else benchmark,
            },
            base.loc[:, ["fold_id", "h", "origin"]].copy(),
            _denominators(6, offset=0.0),
        )

    def _refuses(
        self, frames: dict[str, pd.DataFrame], required: pd.DataFrame,
        denominators: dict[tuple[int, int], float], fragment: str,
    ) -> None:
        with self.assertRaisesRegex(ValueError, fragment):
            _battery(
                frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6,
            )

    # Kills the mutant that silently keeps the first of two rows for one key.
    def test_duplicate_key_refuses_on_either_side(self):
        base = _window(0, 6)
        duplicated = pd.concat([base, base.head(1)], ignore_index=True)
        frames, required, denominators = self._frames(model=duplicated)
        self._refuses(frames, required, denominators, "repeats a \\(fold_id, h, origin\\) key")

        frames, required, denominators = self._frames(benchmark=duplicated)
        self._refuses(frames, required, denominators, "repeats a \\(fold_id, h, origin\\) key")

        frames, required, denominators = self._frames()
        repeated_required = pd.concat([required, required.head(1)], ignore_index=True)
        self._refuses(frames, repeated_required, denominators, "repeats a \\(fold_id, h, origin\\) key")

    # Kills the mutant that lets one origin be scored under two folds.
    def test_the_same_origin_under_two_folds_refuses(self):
        origin = pd.Timestamp("2015-01-01")
        two_folds = pd.DataFrame({
            "fold_id": [0, 1],
            "h": [6, 6],
            "origin": [origin, origin],
            "target_value": [1.0, 1.0],
            "forecast": [1.0, 1.0],
        })
        frames, required, denominators = self._frames(model=two_folds)
        self._refuses(frames, required, denominators, "repeats a monthly origin under two fold")

    # Kills the mutant that averages two contradictory targets instead of refusing.
    def test_conflicting_targets_refuse(self):
        base = _window(0, 6)
        conflicting = _replace_target(base, base["target_value"].to_numpy(dtype=np.float64) + 0.5)
        frames, required, denominators = self._frames(benchmark=conflicting)
        self._refuses(frames, required, denominators, "disagree on target_value")

    # Kills the mutant that casts a null or a fractional key to an integer.
    def test_null_and_non_integral_keys_refuse(self):
        base = _window(0, 6)
        frames, required, denominators = self._frames(model=_with_key(base, 2, "fold_id", None))
        self._refuses(frames, required, denominators, "column 'fold_id' has null value")

        frames, required, denominators = self._frames(model=_with_key(base, 2, "fold_id", 0.5))
        self._refuses(frames, required, denominators, "column 'fold_id' has non-integral value")

        frames, required, denominators = self._frames(model=_with_key(base, 2, "fold_id", "zero"))
        self._refuses(frames, required, denominators, "column 'fold_id' must hold integers")

    # Kills the mutant that mixes horizons inside one comparison.
    def test_mixed_horizons_refuse_on_either_side(self):
        base = _window(0, 6)
        frames, required, denominators = self._frames(model=_with_key(base, 3, "h", 12))
        self._refuses(frames, required, denominators, "carries h value\\(s\\) \\[12\\]")

        frames, required, denominators = self._frames()
        mixed_required = _with_key(required, 3, "h", 12)
        self._refuses(frames, mixed_required, denominators, "carries h value\\(s\\) \\[12\\]")

    # Kills the mutant that quietly appends or drops a row outside the design.
    def test_out_of_design_rows_refuse(self):
        base = _window(0, 6)
        outside = _with_row(
            base, fold_id=0, horizon=6, origin="2030-01-01", target_value=1.0, forecast=1.0,
        )
        frames, required, denominators = self._frames(model=outside)
        self._refuses(frames, required, denominators, "fall outside required_origins")

    # Kills the mutant that lets a model be compared with itself or repeated.
    def test_self_comparison_and_duplicate_benchmarks_refuse(self):
        frames, required, denominators = self._frames()
        with self.assertRaisesRegex(ValueError, "must not contain the model id"):
            _battery(
                frames, required, denominators, benchmarks=(_MODEL_ID,), horizon=6,
            )
        with self.assertRaisesRegex(ValueError, "duplicate benchmark id"):
            _battery(
                frames, required, denominators,
                benchmarks=("matched_random_walk", "matched_random_walk"), horizon=6,
            )

    # Kills the mutant that treats a non-boolean scored flag as a truthy mask.
    def test_a_malformed_scored_flag_refuses(self):
        base = _window(0, 6)
        flagged = base.assign(scored=np.where(np.arange(len(base)) == 1, np.nan, 1.0))
        frames, required, denominators = self._frames(model=flagged)
        self._refuses(frames, required, denominators, "column 'scored' must be boolean")

    # Kills the mutant that accepts an empty case/arm or an unknown period.
    def test_wrong_case_arm_and_period_refuse(self):
        frames, required, denominators = self._frames()
        with self.assertRaisesRegex(ValueError, "case must be a non-empty str"):
            _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6, case="  ")
        with self.assertRaisesRegex(ValueError, "arm must be a non-empty str"):
            _battery(frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6, arm="")
        with self.assertRaisesRegex(ValueError, "period must be one of"):
            _battery(
                frames, required, denominators,
                benchmarks=("matched_random_walk",), horizon=6, period="backtest",
            )

    # Kills the mutant that merges the validation rows into the test comparison.
    def test_validation_and_test_periods_are_distinct(self):
        frames, required, denominators = self._frames()
        validation = _battery(
            frames, required, denominators,
            benchmarks=("matched_random_walk",), horizon=6, period="validation",
        )
        test = _battery(
            frames, required, denominators,
            benchmarks=("matched_random_walk",), horizon=6, period="test",
        )
        self.assertEqual(validation.period, "validation")
        self.assertEqual(test.period, "test")
        self.assertNotEqual(validation.scope, test.scope)
        self.assertTrue(validation.scope.startswith("validation/"))
        self.assertFalse(validation.synthetic)
        self.assertEqual(
            _pair(validation, "matched_random_walk").sample_id,
            _pair(test, "matched_random_walk").sample_id,
        )


class OriginConventionTests(unittest.TestCase):
    """§5.1.9: an origin is a month key, not a particular day of the month."""

    BENCHMARKS: Final[tuple[str, ...]] = ("matched_random_walk", "sarima")

    @staticmethod
    def _month_ends(frame: pd.DataFrame) -> pd.DataFrame:
        """The same rows with every origin moved to its month's last day."""
        moved = frame.copy()
        moved["origin"] = moved["origin"] + pd.offsets.MonthEnd(0)
        return moved

    # Kills the mutant that hashes or pairs the raw spelling: the same months in
    # either convention must give one sample identity and one set of numbers.
    def test_month_start_and_month_end_are_the_same_sample(self):
        frames, required, denominators = _design(6, self.BENCHMARKS)
        starts = _battery(
            frames, required, denominators, benchmarks=self.BENCHMARKS, horizon=6,
        )
        end_frames = {member_id: self._month_ends(frame) for member_id, frame in frames.items()}
        end_required = self._month_ends(required)
        self.assertTrue(bool(end_required["origin"].dt.is_month_end.all()))
        self.assertFalse(bool(end_required["origin"].dt.is_month_start.all()))
        ends = _battery(
            end_frames, end_required, denominators, benchmarks=self.BENCHMARKS, horizon=6,
        )
        self.assertEqual(len(ends.pairs), len(starts.pairs))
        for start_pair, end_pair in zip(starts.pairs, ends.pairs):
            self.assertEqual(start_pair.benchmark_id, end_pair.benchmark_id)
            self.assertEqual(start_pair.sample_id, end_pair.sample_id)
            self.assertEqual(start_pair.paired_observations, end_pair.paired_observations)
            self.assertEqual(start_pair.model_covered, end_pair.model_covered)
            self.assertEqual(start_pair.benchmark_covered, end_pair.benchmark_covered)
            self.assertEqual(start_pair.missing_fold_ids, end_pair.missing_fold_ids)
            self.assertEqual(start_pair.calendar_span_months, end_pair.calendar_span_months)
            self.assertEqual(start_pair.calendar_gap_count, end_pair.calendar_gap_count)
            self.assertEqual(start_pair.model_mase_per_fold, end_pair.model_mase_per_fold)
            self.assertEqual(start_pair.benchmark_mase_per_fold, end_pair.benchmark_mase_per_fold)
            self.assertEqual(
                tuple(
                    (record.statistic, record.status, record.signed_statistic, record.p_value)
                    for record in start_pair.statistics
                ),
                tuple(
                    (record.statistic, record.status, record.signed_statistic, record.p_value)
                    for record in end_pair.statistics
                ),
            )

    # Kills the mutant that accepts any day of the month: a mid-month origin is
    # not a month key, and the refusal names the offending value.
    def test_a_mid_month_origin_refuses_naming_the_value(self):
        frames, required, denominators = _design(6, ("matched_random_walk",))
        mid_month_required = required.copy()
        mid_month_required.loc[mid_month_required.index[3], "origin"] = pd.Timestamp("2015-01-15")
        with self.assertRaisesRegex(ValueError, "2015-01-15"):
            _battery(
                frames, mid_month_required, denominators,
                benchmarks=("matched_random_walk",), horizon=6,
            )
        mid_month_frame = self._month_ends(frames[_MODEL_ID])
        mid_month_frame.loc[mid_month_frame.index[5], "origin"] = pd.Timestamp("2015-06-15")
        with self.assertRaisesRegex(ValueError, "2015-06-15"):
            _battery(
                {
                    _MODEL_ID: mid_month_frame,
                    "matched_random_walk": frames["matched_random_walk"],
                },
                required,
                denominators,
                benchmarks=("matched_random_walk",),
                horizon=6,
            )

    # Kills the mutant that compares raw dates: a month-end member frame must
    # pair with a month-start required design on the same months.
    def test_month_end_frames_pair_with_month_start_required_origins(self):
        frames, required, denominators = _design(6, ("matched_random_walk",))
        self.assertTrue(bool(required["origin"].dt.is_month_start.all()))
        end_frames = {member_id: self._month_ends(frame) for member_id, frame in frames.items()}
        pair = _pair(
            _battery(
                end_frames, required, denominators,
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.required_origins, 108)
        self.assertEqual(pair.paired_observations, 108)
        self.assertEqual(pair.model_covered, 108)
        self.assertEqual(pair.benchmark_covered, 108)
        self.assertEqual(pair.missing_model_keys, 0)
        self.assertEqual(pair.missing_benchmark_keys, 0)

    # Kills the mutant that accepts only the fixture convention: the notebook's
    # real fold geometry is a month-end grid, and compare must accept it.
    def test_the_notebooks_month_end_fold_geometry_is_accepted(self):
        index = pd.date_range("1990-01-31", periods=420, freq="ME")
        self.assertTrue(bool(index.is_month_end.all()))
        windows = timing.build_monthly_folds(index, timing.TimingPolicy(), n_folds=3)
        self.assertEqual(len(windows), 3)
        window = windows[0]
        origins = pd.DatetimeIndex(window.month_ends)
        self.assertTrue(bool(origins.is_month_end.all()))
        self.assertFalse(bool(origins.is_month_start.all()))
        base = pd.DataFrame({
            "fold_id": int(window.fold_id),
            "h": 6,
            "origin": origins,
        })
        positions = np.arange(len(base), dtype=np.float64)
        base["target_value"] = 2.0 + np.sin(positions / 3.0) + 0.05 * positions
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        target = base["target_value"].to_numpy(dtype=np.float64)
        frames = {
            _MODEL_ID: _forecast_frame(base, target + 0.4 * np.sin(positions / 8.0)),
            "matched_random_walk": _forecast_frame(
                base, target + 0.9 * np.sin(positions / 8.0 + 1.1),
            ),
        }
        pair = _pair(
            _battery(
                frames, required, {(int(window.fold_id), 6): 1.0},
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.required_origins, len(origins))
        self.assertEqual(pair.paired_observations, len(origins))
        self.assertEqual(pair.calendar_span_months, len(origins))
        self.assertEqual(_record(pair, "giacomini_white").status, "estimable")


class ScoreabilityAndMaseTests(unittest.TestCase):
    """§5.1.10: the scored mask, the pair-bound MASE and the denominator guards."""

    # Kills the mutant that drops an unscored row from the coverage arithmetic
    # instead of only from the loss arithmetic.
    def test_an_unscored_row_is_excluded_from_arithmetic_but_kept_in_coverage(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        positions = np.arange(len(base), dtype=np.float64)
        model_frame = _forecast_frame(base, target + 0.4 * np.sin(positions / 8.0))
        benchmark_frame = _forecast_frame(base, target + 0.9 * np.sin(positions / 8.0 + 1.1))
        mask = np.ones(len(base), dtype=bool)
        mask[:6] = False
        model_frame["scored"] = mask
        benchmark_frame["scored"] = mask
        frames = {_MODEL_ID: model_frame, "matched_random_walk": benchmark_frame}
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.required_origins, 108)
        self.assertEqual(pair.paired_observations, 102)
        self.assertEqual(pair.model_covered, 102)
        self.assertEqual(pair.benchmark_covered, 102)
        self.assertEqual(pair.missing_model_keys, 6)
        self.assertEqual(pair.missing_benchmark_keys, 6)
        self.assertEqual(pair.missing_fold_ids, (0,))
        self.assertIn("incomplete_folds:1", pair.notes)
        self.assertEqual(_record(pair, "giacomini_white").n_obs, 102)

    # Kills the mutant that keeps a row the scoreable mask excluded: a NaN forecast
    # must not reach the statistic as a silent skip.
    def test_no_row_is_silently_skipped_after_pairing(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        positions = np.arange(len(base), dtype=np.float64)
        model_frame = _forecast_frame(base, target + 0.4 * np.sin(positions / 8.0))
        benchmark_frame = _forecast_frame(base, target + 0.9 * np.sin(positions / 8.0 + 1.1))
        benchmark_frame.loc[benchmark_frame.index[3], "forecast"] = np.nan
        frames = {_MODEL_ID: model_frame, "matched_random_walk": benchmark_frame}
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.paired_observations, 107)
        self.assertEqual(pair.missing_benchmark_keys, 1)
        self.assertEqual(pair.missing_model_keys, 0)
        self.assertEqual(_record(pair, "giacomini_white").n_obs, 107)
        # The unscored origin sits in fold 0, whose 35 remaining rows still form a fold.
        self.assertEqual([fold for fold, _ in pair.benchmark_mase_per_fold], [0, 1, 2])

    # Kills the mutant that pools the folds before dividing by a single scale: with
    # unequal fold scales the pooled ratio, the mean and the median all differ.
    def test_unequal_fold_scales_make_the_pooled_mean_and_median_differ(self):
        base = _base_design(6)
        counts = base.groupby("fold_id").size()
        errors = []
        for fold_id in (0, 1, 2):
            if fold_id == 0:
                errors.append(np.full(int(counts[fold_id]), 1.0))
            elif fold_id == 1:
                errors.append(np.full(int(counts[fold_id]), 4.0))
            else:
                errors.append(np.full(int(counts[fold_id]), 9.0))
        error_model = np.concatenate(errors)
        error_benchmark = np.full(len(base), 4.0)
        target = base["target_value"].to_numpy(dtype=np.float64)
        frames = {
            _MODEL_ID: _forecast_frame(base, target - error_model),
            "matched_random_walk": _forecast_frame(base, target - error_benchmark),
        }
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        denominators = {(0, 6): 1.0, (1, 6): 4.0, (2, 6): 9.0}
        pair = _pair(
            _battery(
                frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.model_mase_per_fold, ((0, 1.0), (1, 1.0), (2, 1.0)))
        self.assertEqual(pair.benchmark_mase_per_fold, ((0, 4.0), (1, 1.0), (2, 4.0 / 9.0)))
        self.assertTrue(math.isclose(pair.model_mase_mean, 1.0, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(pair.model_mase_median, 1.0, rel_tol=_REL_TOL))
        self.assertTrue(
            math.isclose(pair.benchmark_mase_mean, (4.0 + 1.0 + 4.0 / 9.0) / 3.0, rel_tol=_REL_TOL)
        )
        self.assertTrue(math.isclose(pair.benchmark_mase_median, 1.0, rel_tol=_REL_TOL))
        self.assertFalse(math.isclose(pair.benchmark_mase_mean, pair.benchmark_mase_median, rel_tol=1e-6))

    # Kills the mutant that scores the two members on different rows: both MASE
    # families are computed on the identical pair sample, so they differ only
    # through the forecasts.
    def test_both_mase_inputs_use_the_identical_pair_sample(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        positions = np.arange(len(base), dtype=np.float64)
        model_frame = _forecast_frame(base, target + 0.4 * np.sin(positions / 8.0))
        benchmark_frame = _forecast_frame(base, target + 0.9 * np.sin(positions / 8.0 + 1.1))
        benchmark_frame.loc[benchmark_frame.index[:6], "forecast"] = np.nan
        frames = {_MODEL_ID: model_frame, "matched_random_walk": benchmark_frame}
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.paired_observations, 102)
        self.assertEqual(
            tuple(fold for fold, _ in pair.model_mase_per_fold),
            tuple(fold for fold, _ in pair.benchmark_mase_per_fold),
        )
        self.assertNotEqual(pair.model_mase_per_fold, pair.benchmark_mase_per_fold)
        self.assertLess(pair.model_mase_median, pair.benchmark_mase_median)
        # The pair sample is 102 rows, but the model's own coverage is all 108, so
        # the two families are not the same statistic.
        self.assertEqual(pair.model_own_coverage, 108)
        self.assertEqual(pair.benchmark_own_coverage, 102)
        self.assertNotEqual(pair.model_own_mase_median, pair.model_mase_median)

    # Kills the mutant that substitutes, clamps or ignores a bad denominator.
    def test_zero_negative_missing_and_non_finite_denominators_refuse(self):
        frames, required, _ = _panel(
            6, targets=1.0, model_forecast=0.5, benchmark_forecast=2.0, benchmark="matched_random_walk",
        )
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "must be finite and strictly positive"):
                _battery(
                    frames, required, {(0, 6): bad, (1, 6): 1.0, (2, 6): 1.0},
                    benchmarks=("matched_random_walk",), horizon=6,
                )
        with self.assertRaisesRegex(ValueError, "no MASE denominator for \\(fold_id, h\\)"):
            _battery(
                frames, required, {(0, 6): 1.0}, benchmarks=("matched_random_walk",), horizon=6,
            )

    # Kills the mutant that reports a zero-overlap pair as MASE 0.0: coverage stays
    # visible, MASE is None and the statistic refuses with a named reason.
    def test_zero_overlap_keeps_coverage_and_reports_no_mase(self):
        base = _base_design(6)
        fold_zero = base.loc[base["fold_id"] == 0]
        fold_one = base.loc[base["fold_id"] == 1]
        frames = {
            _MODEL_ID: _forecast_frame(fold_zero, fold_zero["target_value"].to_numpy(dtype=np.float64)),
            "matched_random_walk": _forecast_frame(
                fold_one, fold_one["target_value"].to_numpy(dtype=np.float64),
            ),
        }
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        self.assertEqual(pair.paired_observations, 0)
        self.assertEqual(pair.model_covered, _ORIGINS_PER_FOLD)
        self.assertEqual(pair.benchmark_covered, _ORIGINS_PER_FOLD)
        self.assertIn("zero_overlap", pair.notes)
        self.assertIsNone(pair.model_mase_mean)
        self.assertIsNone(pair.model_mase_median)
        self.assertIsNone(pair.benchmark_mase_mean)
        self.assertIsNone(pair.benchmark_mase_median)
        self.assertEqual(pair.model_mase_per_fold, ())
        record = _record(pair, "giacomini_white")
        self.assertEqual(record.reason, "zero_overlap")
        self.assertEqual(record.n_obs, 0)
        self.assertIsNone(record.p_value)
        self.assertIsNone(record.n_eff)


class EffectiveSampleSizeTests(unittest.TestCase):
    """§5.1.11: n_eff is reported, computed on the pair's own rows, and never used as T."""

    # Kills the mutant that leaves an estimable record without its effective sample.
    def test_every_estimable_record_carries_n_eff(self):
        frames, required, denominators = _design(
            6, ("matched_random_walk", "sarima", "xgboost"),
        )
        report = _battery(
            frames, required, denominators,
            benchmarks=("matched_random_walk", "sarima", "xgboost"), horizon=6,
        )
        estimable = 0
        for pair in report.pairs:
            for record in pair.statistics:
                if record.status == "estimable":
                    estimable += 1
                    self.assertIsNotNone(record.n_eff, record.statistic)
                    self.assertGreater(record.n_eff, 0.0)
                    self.assertTrue(math.isfinite(record.n_eff))
        self.assertEqual(estimable, 5)

    # Kills the mutant that calls n_eff on the wrong frame (the member's own rows
    # rather than the pair's), or with the wrong horizon.
    def test_n_eff_is_called_on_the_pairs_own_frame(self):
        frames, required, denominators = _design(6, ("matched_random_walk",))
        recorded: list[tuple[int, int]] = []
        original = inference.n_eff

        def recorder(frame: pd.DataFrame, horizon: int) -> float:
            recorded.append((len(frame), int(horizon)))
            return original(frame, horizon)

        inference.n_eff = recorder
        try:
            report = _battery(
                frames, required, denominators, benchmarks=("matched_random_walk",), horizon=6,
            )
        finally:
            inference.n_eff = original

        pair = _pair(report, "matched_random_walk")
        self.assertEqual(recorded, [(pair.paired_observations, 6)])
        record = _record(pair, "giacomini_white")
        self.assertTrue(math.isclose(record.n_eff, pair.paired_observations / 6, rel_tol=_REL_TOL))
        self.assertTrue(math.isclose(record.n_eff, 108 / 6, rel_tol=_REL_TOL))

    # Kills the mutant that divides the standard error by n_eff instead of T: the
    # standard error must be sqrt(Omega/T), which is sqrt(h) times smaller.
    def test_the_standard_error_divides_by_observations_not_effective_observations(self):
        values = np.asarray(
            tuple(-0.4 + 0.8 * math.sin(index / 2.0) + 0.3 * math.cos(index / 7.0) for index in range(108)),
            dtype=np.float64,
        )
        record = inference._giacomini_white(values, horizon=6)
        self.assertEqual(record.status, "estimable")
        lags = inference._bandwidth(values.size, 6)
        omega = _reference_lrv(values, lags, overlap_lags=5)
        self.assertTrue(math.isclose(record.long_run_variance, omega, rel_tol=_REL_TOL))
        observed = record.mean_differential / record.signed_statistic
        self.assertTrue(math.isclose(observed, math.sqrt(omega / values.size), rel_tol=_REL_TOL))
        effective = values.size / 6
        self.assertFalse(
            math.isclose(observed, math.sqrt(omega / effective), rel_tol=1e-6),
            "the standard error must not be sqrt(Omega/n_eff)",
        )
        self.assertTrue(
            math.isclose(math.sqrt(omega / effective), math.sqrt(6.0) * observed, rel_tol=_REL_TOL)
        )

    # Kills the mutant that refers DM+HLN to n_eff-1 degrees of freedom.
    def test_dm_hln_degrees_of_freedom_is_observations_minus_one(self):
        values = np.asarray(
            tuple(-0.4 + 0.8 * math.sin(index / 2.0) + 0.3 * math.cos(index / 7.0) for index in range(108)),
            dtype=np.float64,
        )
        record = inference._diebold_mariano_hln(values, horizon=6)
        self.assertEqual(record.status, "estimable")
        self.assertEqual(record.degrees_of_freedom, 107.0)
        self.assertTrue(math.isclose(record.degrees_of_freedom, values.size - 1, rel_tol=_REL_TOL))
        self.assertFalse(math.isclose(record.degrees_of_freedom, values.size / 6 - 1, rel_tol=1e-6))
        self.assertTrue(
            math.isclose(
                record.p_value, 2.0 * float(stats.t.sf(abs(record.signed_statistic), df=107)),
                rel_tol=_REL_TOL,
            )
        )


class DispatchAndTailTests(unittest.TestCase):
    """§5.1.12: the fixed dispatch table and the one tail-aware direction guard."""

    MANDATORY: Final[tuple[str, ...]] = (
        "matched_random_walk", "atkeson_ohanian", "seasonal_naive", "bridge", "sarima", "xgboost",
    )

    @classmethod
    def _six(cls) -> inference.BatteryReport:
        """One report over all six mandatory benchmarks plus the optional UC-SV."""
        frames, required, denominators = _design(6, cls.MANDATORY + ("uc_sv",))
        return _battery(
            frames, required, denominators, benchmarks=cls.MANDATORY + ("uc_sv",), horizon=6,
        )

    # Kills the mutant that dispatches CW or DM+HLN to the wrong benchmark.
    def test_every_mandatory_pair_carries_gw_and_only_sarima_carries_cw(self):
        report = self._six()
        self.assertEqual(tuple(pair.benchmark_id for pair in report.pairs), self.MANDATORY + ("uc_sv",))
        for pair in report.pairs:
            names = tuple(record.statistic for record in pair.statistics)
            self.assertIn("giacomini_white", names, pair.benchmark_id)
            self.assertEqual(names[0], "giacomini_white", pair.benchmark_id)
            if pair.benchmark_id == "sarima":
                self.assertEqual(names, ("giacomini_white", "clark_west"))
            elif pair.benchmark_id == "xgboost":
                self.assertEqual(names, ("giacomini_white", "diebold_mariano_hln"))
            elif pair.benchmark_id == "uc_sv":
                self.assertEqual(names, ("giacomini_white", "diebold_mariano_hln"))
            else:
                self.assertEqual(names, ("giacomini_white",), pair.benchmark_id)
        self.assertEqual(
            [pair.benchmark_id for pair in report.pairs if len(pair.statistics) == 1],
            ["matched_random_walk", "atkeson_ohanian", "seasonal_naive", "bridge"],
        )

    # Kills the mutant that reads a negative CW statistic as a loss: the lower tail
    # is never tested, so it is inconclusive and never significant.
    def test_a_negative_cw_statistic_is_upper_tail_inconclusive(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        positions = np.arange(len(base), dtype=np.float64)
        # The model's error is a flat +1.0 and the benchmark's a smaller +0.2, so
        # f = 2*e_A*(e_B - e_A) is decisively negative: no upper-tail evidence.
        model_frame = _forecast_frame(base, target - 1.0)
        benchmark_frame = _forecast_frame(base, target - (0.2 + 0.05 * np.sin(positions / 3.0)))
        frames = {_MODEL_ID: model_frame, "sarima": benchmark_frame}
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(frames, required, _denominators(6, offset=0.0), benchmarks=("sarima",), horizon=6),
            "sarima",
        )
        cw = _record(pair, "clark_west")
        self.assertEqual(cw.status, "estimable")
        self.assertLess(cw.signed_statistic, -5.0)
        self.assertGreater(cw.p_value, 0.5)
        self.assertEqual(cw.verdict, "inconclusive")
        self.assertFalse(cw.significant)
        self.assertGreater(cw.mean_squared_loss_difference, 0.0)

    # Kills the mutant that maps a positive GW rejection to a win: the sign carries
    # the direction, so a positive z is a significant loss.
    def test_a_significant_positive_gw_statistic_is_a_loss(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        positions = np.arange(len(base), dtype=np.float64)
        model_frame = _forecast_frame(base, target - 1.0)
        benchmark_frame = _forecast_frame(base, target - (0.2 + 0.05 * np.sin(positions / 3.0)))
        frames = {_MODEL_ID: model_frame, "matched_random_walk": benchmark_frame}
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        pair = _pair(
            _battery(
                frames, required, _denominators(6, offset=0.0),
                benchmarks=("matched_random_walk",), horizon=6,
            ),
            "matched_random_walk",
        )
        gw = _record(pair, "giacomini_white")
        self.assertEqual(gw.status, "estimable")
        self.assertGreater(gw.signed_statistic, 5.0)
        self.assertLess(gw.p_value, inference.ALPHA)
        self.assertEqual(gw.verdict, "loss")
        self.assertTrue(gw.significant)
        self.assertGreater(gw.mean_squared_loss_difference, 0.0)

    # Kills the mutant that grows a caller-supplied ``nested`` flag or a statistic list.
    def test_dispatch_has_no_nested_parameter_path(self):
        parameters = inspect.signature(inference.compare).parameters
        self.assertNotIn("nested", parameters)
        self.assertNotIn("statistics", parameters)
        self.assertNotIn("dispatch", parameters)
        with self.assertRaises(TypeError):
            inference.compare(  # type: ignore[call-arg]
                {}, model_id=_MODEL_ID, benchmarks=("matched_random_walk",), horizon=6,
                mase_denominators={}, required_origins=pd.DataFrame(columns=["fold_id", "h", "origin"]),
                period="test", case="baseline", arm="full", nested=True,
            )
        self.assertNotIn("nested", inference.DISPATCH)
        for benchmark_id, names in inference.DISPATCH.items():
            self.assertEqual(names[0], "giacomini_white", benchmark_id)


class GatingVerdictTests(unittest.TestCase):
    """§5.1.13-14: the h=6 conjunction, its precedence and its refusals."""

    MANDATORY: Final[tuple[str, ...]] = (
        "matched_random_walk", "atkeson_ohanian", "seasonal_naive", "bridge", "sarima", "xgboost",
    )
    #: The benchmark error every pair in this class is built from: a squared loss of
    #: 1.0, so a differential of -0.96 is a model error of 0.2.
    BENCHMARK_ERROR: Final[float] = 1.0

    def _build(
        self,
        *,
        model_signs: NDArray[np.float64],
        differential: NDArray[np.float64],
        benchmark_signs: NDArray[np.float64] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
        """A six-benchmark design with prescribed error signs and differentials."""
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        if benchmark_signs is None:
            benchmark_signs = np.ones(len(base), dtype=np.float64)
        benchmark_errors = self.BENCHMARK_ERROR * benchmark_signs
        model_errors = np.sqrt(benchmark_errors ** 2 + differential) * model_signs
        frames = {_MODEL_ID: _forecast_frame(base, target - model_errors)}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(base, target - benchmark_errors)
        return frames, base.loc[:, ["fold_id", "h", "origin"]].copy(), _denominators(6, offset=0.0)

    def _report(
        self, frames: dict[str, pd.DataFrame], required: pd.DataFrame,
        denominators: dict[tuple[int, int], float],
        *, benchmarks: Sequence[str] | None = None, period: str = "test",
    ) -> inference.BatteryReport:
        return _battery(
            frames, required, denominators,
            benchmarks=self.MANDATORY if benchmarks is None else benchmarks,
            horizon=6, period=period,
        )

    def _all_winning(self) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
        return _strong_win_design(6, self.MANDATORY)

    def _assert_gate(
        self, frames: dict[str, pd.DataFrame], required: pd.DataFrame,
        denominators: dict[tuple[int, int], float], *, period: str = "test",
    ) -> inference.GatingVerdict:
        return inference.gating_verdict(self._report(frames, required, denominators, period=period))

    @staticmethod
    def _named(verdict: inference.GatingVerdict, benchmark_id: str) -> inference.PairGateReason:
        matches = [pair for pair in verdict.pairs if pair.benchmark_id == benchmark_id]
        if len(matches) != 1:
            raise AssertionError(f"expected one gate reason for {benchmark_id!r}; got {len(matches)}")
        return matches[0]

    # Kills the mutant that demands only one half of the conjunction.
    def test_all_six_mase_improvements_and_gw_wins_pass(self):
        verdict = self._assert_gate(*self._all_winning())
        self.assertEqual(verdict.status, "pass")
        self.assertEqual(verdict.reasons, ())
        self.assertEqual(len(verdict.pairs), 6)
        for pair in verdict.pairs:
            self.assertTrue(pair.mase_improvement, pair.benchmark_id)
            self.assertEqual(pair.gw_verdict, "win", pair.benchmark_id)
            self.assertEqual(pair.reasons, (), pair.benchmark_id)
            self.assertGreater(pair.paired_observations, 0, pair.benchmark_id)
            self.assertEqual(pair.required_origins, pair.paired_observations, pair.benchmark_id)

    # Kills the mutant that reads a tie as a beat: the gate needs a strict improvement.
    def test_one_median_tie_fails(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        frames = {_MODEL_ID: _forecast_frame(base, target - _fixed_errors(base, 0.5))}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(base, target - 1.0)
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        denominators = _denominators(6, offset=0.0)

        # Without the tie every pair is merely unestimable, which is not a failure.
        self.assertEqual(
            inference.gating_verdict(self._report(frames, required, denominators)).status,
            "not_established",
        )

        # Bridge's per-fold MAE is 0.3, 0.5 and 0.9 against the model's flat 0.5, so
        # the two median MASEs are exactly equal: a tie, not a beat.
        tied = _replace_frame(
            frames, "bridge", _forecast_frame(base, target - _fold_errors(base, (0.3, 0.5, 0.9))),
        )
        verdict = inference.gating_verdict(self._report(tied, required, denominators))
        self.assertEqual(verdict.status, "fail")
        tie_pair = self._named(verdict, "bridge")
        self.assertTrue(tie_pair.mase_available)
        self.assertFalse(tie_pair.mase_improvement)
        self.assertIn("no_mase_improvement", tie_pair.reasons)
        self.assertTrue(self._named(verdict, "matched_random_walk").mase_improvement)

    # Kills the mutant that treats an unchanged median as good enough.
    def test_one_strictly_worse_mase_fails(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        frames = {_MODEL_ID: _forecast_frame(base, target - _fixed_errors(base, 0.5))}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(base, target - 1.0)
        worse = _replace_frame(
            frames, "seasonal_naive",
            _forecast_frame(base, target - _fold_errors(base, (0.3, 0.4, 0.45))),
        )
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = self._report(worse, required, _denominators(6, offset=0.0))
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "fail")
        worse_pair = self._named(verdict, "seasonal_naive")
        self.assertFalse(worse_pair.mase_improvement)
        self.assertIn("no_mase_improvement", worse_pair.reasons)
        self.assertTrue(self._named(verdict, "bridge").mase_improvement)

    # Kills the mutant that lets a favourable MASE override a significant GW loss:
    # the model's median fold MAE is 0.1 against the benchmark's 0.5, yet its mean
    # squared error is far larger because one fold's errors are enormous.
    def test_one_significant_gw_loss_fails_even_when_mase_improves(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        model_errors = np.where(base["fold_id"].to_numpy() == 2, 3.0, 0.1)
        frames = {_MODEL_ID: _forecast_frame(base, target - model_errors)}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(base, target - 0.5)
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = self._report(frames, required, _denominators(6, offset=0.0))
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "fail")
        for pair in verdict.pairs:
            self.assertTrue(pair.mase_improvement, pair.benchmark_id)
            self.assertEqual(pair.gw_verdict, "loss", pair.benchmark_id)
            self.assertIn("gw_loss", pair.reasons, pair.benchmark_id)
        lost = _record(_pair(report, "sarima"), "giacomini_white")
        self.assertGreater(lost.signed_statistic, 0.0)
        self.assertLess(lost.p_value, inference.ALPHA)

    # Kills the mutant that turns an inconclusive primary test into a pass.
    def test_one_inconclusive_gw_is_not_established(self):
        count = len(_base_design(6))
        # 104 origins at -0.96 and 4 at +24.96: the mean differential is exactly
        # zero, so z is zero and GW cannot reject, while the median MASE improves.
        differential = np.full(count, -0.96)
        differential[[10, 40, 70, 100]] = 24.96
        self.assertAlmostEqual(float(differential.sum()), 0.0, places=12)
        signs = np.ones(count, dtype=np.float64)
        frames, required, denominators = self._build(model_signs=signs, differential=differential)
        report = self._report(frames, required, denominators)
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "not_established")
        for pair in verdict.pairs:
            self.assertTrue(pair.mase_improvement, pair.benchmark_id)
            self.assertEqual(pair.gw_verdict, "inconclusive", pair.benchmark_id)
            self.assertIn("gw_inconclusive", pair.reasons)
        gw = _record(_pair(report, "matched_random_walk"), "giacomini_white")
        self.assertTrue(math.isclose(gw.signed_statistic, 0.0, abs_tol=1e-12))

    # Kills the mutant that reports an unestimable primary test as a pass.
    def test_one_unestimable_gw_is_not_established(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        # Constant errors give a constant differential: Omega is exactly zero.
        frames = {_MODEL_ID: _forecast_frame(base, target - _fixed_errors(base, 0.5))}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(base, target - _fixed_errors(base, 1.0))
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = self._report(frames, required, _denominators(6, offset=0.0))
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "not_established")
        for pair in verdict.pairs:
            self.assertFalse(pair.gw_estimable, pair.benchmark_id)
            self.assertIn("gw_not_estimable", pair.reasons)

    # Kills the mutant that treats "nothing to compare" as a pass or as a failure.
    def test_zero_overlap_is_not_established(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        fold_zero = base.loc[base["fold_id"] == 0]
        elsewhere = base.loc[base["fold_id"] != 0]
        frames = {_MODEL_ID: _forecast_frame(fold_zero, fold_zero["target_value"].to_numpy(dtype=np.float64))}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(
                elsewhere, elsewhere["target_value"].to_numpy(dtype=np.float64) + 1.0,
            )
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = self._report(frames, required, _denominators(6, offset=0.0))
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "not_established")
        for pair in verdict.pairs:
            self.assertIn("zero_overlap", pair.reasons)
            self.assertEqual(pair.gw_verdict, "not_estimable")
            self.assertFalse(pair.mase_available)

    # Kills the mutant that lets one pair's uncertainty mask another pair's failure.
    def test_fail_takes_precedence_over_another_pairs_uncertainty(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        frames, required, denominators = self._all_winning()
        worse = _forecast_frame(base, target - _fold_errors(base, (0.02, 0.05, 0.08)))
        absent = _forecast_frame(base.iloc[0:0], np.zeros(0, dtype=np.float64))
        contaminated = _replace_frame(frames, "bridge", worse)
        contaminated = _replace_frame(contaminated, "seasonal_naive", absent)
        report = self._report(contaminated, required, denominators)
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "fail")
        self.assertIn("no_mase_improvement", self._named(verdict, "bridge").reasons)
        self.assertIn("gw_not_estimable", self._named(verdict, "seasonal_naive").reasons)
        self.assertEqual(self._named(verdict, "sarima").reasons, ())

    # Kills the mutant that lets the optional UC-SV pair enter the six-way gate.
    def test_an_optional_uc_sv_pair_cannot_change_the_mandatory_result(self):
        base = _base_design(6)
        frames, required, denominators = self._all_winning()
        self.assertEqual(self._assert_gate(frames, required, denominators).status, "pass")

        # A UC-SV pair with no overlapping origin can only be reported, never gated.
        absent = _forecast_frame(base.iloc[0:0], np.zeros(0, dtype=np.float64))
        with_optional = self._report(
            _replace_frame(frames, "uc_sv", absent), required, denominators,
            benchmarks=self.MANDATORY + ("uc_sv",),
        )
        self.assertEqual(len(with_optional.pairs), 7)
        self.assertEqual(_record(_pair(with_optional, "uc_sv"), "giacomini_white").status, "not_estimable")
        verdict = inference.gating_verdict(with_optional)
        self.assertEqual(verdict.status, "pass")
        self.assertEqual(len(verdict.pairs), 6)
        self.assertNotIn("uc_sv", [pair.benchmark_id for pair in verdict.pairs])

    # Kills the mutant that lets a supplementary rejection stand in for GW.
    def test_a_significant_cw_or_dm_never_substitutes_for_gw(self):
        base = _base_design(6)
        target = base["target_value"].to_numpy(dtype=np.float64)
        # Blocked-sign model errors of magnitude 0.1 against a constant benchmark
        # error of 1.0: the squared differential is a constant, so GW refuses, while
        # CW's forecast-difference adjustment still varies and rejects strongly.
        # Signs run in 8-month blocks rather than alternating: a lag-1 flip makes
        # the truncated MA(h-1) Omega non-positive, which is a refusal not a win.
        signs = np.where((np.arange(len(base)) // 8) % 2 == 0, 1.0, -1.0)
        frames = {_MODEL_ID: _forecast_frame(base, target - 0.1 * signs)}
        for benchmark_id in self.MANDATORY:
            frames[benchmark_id] = _forecast_frame(base, target - 1.0)
        required = base.loc[:, ["fold_id", "h", "origin"]].copy()
        report = self._report(frames, required, _denominators(6, offset=0.0))
        verdict = inference.gating_verdict(report)
        self.assertNotEqual(verdict.status, "pass")
        self.assertEqual(verdict.status, "not_established")
        for benchmark_id in self.MANDATORY:
            pair = _pair(report, benchmark_id)
            self.assertTrue(pair.model_mase_median < pair.benchmark_mase_median, benchmark_id)
            self.assertEqual(_record(pair, "giacomini_white").status, "not_estimable", benchmark_id)

        cw = _record(_pair(report, "sarima"), "clark_west")
        self.assertEqual(cw.status, "estimable")
        self.assertEqual(cw.role, "supplementary")
        self.assertGreater(cw.signed_statistic, 0.0)
        self.assertLess(cw.p_value, inference.ALPHA)
        self.assertEqual(cw.verdict, "win")
        self.assertEqual(_record(_pair(report, "xgboost"), "diebold_mariano_hln").status, "not_estimable")

    # Kills the mutant that lets DM+HLN disagree with GW in direction: DM shares the
    # raw differential, so its sign can never be the opposite of GW's.
    def test_dm_hln_never_contradicts_the_direction_of_gw(self):
        frames, required, denominators = _strong_win_design(6, self.MANDATORY)
        report = self._report(frames, required, denominators)
        pair = _pair(report, "xgboost")
        gw = _record(pair, "giacomini_white")
        dm = _record(pair, "diebold_mariano_hln")
        self.assertEqual(gw.verdict, "win")
        self.assertEqual(dm.verdict, "win")
        self.assertLess(gw.signed_statistic, 0.0)
        self.assertLess(dm.signed_statistic, 0.0)
        self.assertGreater(gw.signed_statistic * dm.signed_statistic, 0.0)

    # Kills the mutant that drops the synthetic qualification on a passing gate.
    def test_a_synthetic_pass_carries_the_synthetic_qualification(self):
        frames, required, denominators = self._all_winning()
        report = self._report(frames, required, denominators, period="synthetic")
        self.assertTrue(report.synthetic)
        verdict = inference.gating_verdict(report)
        self.assertEqual(verdict.status, "pass")
        self.assertTrue(verdict.synthetic)
        self.assertIn("synthetic - not an empirical result", verdict.reasons)

    # Kills the mutant that lets the gate run outside its registered scope.
    def test_refuses_a_horizon_other_than_six(self):
        for horizon in (1, 3, 12):
            frames, required, denominators = _design(horizon, self.MANDATORY)
            report = _battery(
                frames, required, denominators, benchmarks=self.MANDATORY, horizon=horizon,
            )
            with self.assertRaisesRegex(ValueError, "applies to h=6 only"):
                inference.gating_verdict(report)

    # Kills the mutant that evaluates the operational gate on validation rows.
    def test_refuses_a_validation_period_report(self):
        frames, required, denominators = self._all_winning()
        report = self._report(frames, required, denominators, period="validation")
        with self.assertRaisesRegex(ValueError, "refuses a validation-period report"):
            inference.gating_verdict(report)

    # Kills the mutant that accepts an alpha the report was not registered at.
    def test_refuses_an_invalid_alpha(self):
        frames, required, denominators = self._all_winning()
        report = self._report(frames, required, denominators)
        self.assertEqual(report.alpha, inference.ALPHA)
        with self.assertRaisesRegex(ValueError, "is not the registered"):
            inference.gating_verdict(dataclasses.replace(report, alpha=0.05))

    # The regression for the old "one shared sample id" refusal. PR-14.3/D-094
    # intersect every pair on its own origins, so a real panel with unequal
    # coverage carries as many sample ids as it has distinct row sets; the gate
    # combines per-pair verdicts, never one pooled sample, so unequal coverage
    # must still produce a verdict. Fails against the old code, which raised.
    def test_pairs_with_different_coverage_still_gate(self):
        frames, required, denominators = self._all_winning()
        complete = self._report(frames, required, denominators)
        self.assertEqual(len({pair.sample_id for pair in complete.pairs}), 1)

        # One benchmark misses five of fold 0's origins; every other pair keeps
        # the full design, so the six ids can no longer agree.
        total = len(required)
        short = _replace_frame(
            frames, "xgboost", frames["xgboost"].drop(frames["xgboost"].index[:5]),
        )
        report = self._report(short, required, denominators)
        self.assertEqual(len(report.pairs), len(self.MANDATORY))
        self.assertGreater(len({pair.sample_id for pair in report.pairs}), 1)
        self.assertEqual(_pair(report, "xgboost").paired_observations, total - 5)
        for benchmark_id in self.MANDATORY:
            if benchmark_id != "xgboost":
                self.assertEqual(
                    _pair(report, benchmark_id).paired_observations, total, benchmark_id,
                )

        verdict = inference.gating_verdict(report)
        self.assertIn(verdict.status, {"pass", "fail", "not_established"})
        self.assertEqual(len(verdict.pairs), len(self.MANDATORY))

    # Kills the mutant that accepts any string as a pair's identity: the id must
    # be the SHA-256 of that pair's own paired keys.
    def test_refuses_a_malformed_sample_id(self):
        frames, required, denominators = self._all_winning()
        report = self._report(frames, required, denominators)
        original = report.pairs[-1]
        self.assertEqual(len(original.sample_id), 64)
        self.assertEqual(original.sample_id, original.sample_id.lower())

        malformed = dataclasses.replace(original, sample_id="not-a-digest")
        spliced = dataclasses.replace(report, pairs=report.pairs[:-1] + (malformed,))
        with self.assertRaisesRegex(ValueError, "malformed sample id"):
            inference.gating_verdict(spliced)

    # Kills the mutant that drops the missing-mandatory guard: a five-pair
    # all-win report would otherwise become a vacuous pass.
    def test_refuses_a_missing_mandatory_benchmark(self):
        report = self._report(*self._all_winning())
        spliced = dataclasses.replace(report, pairs=report.pairs[:-1])
        with self.assertRaisesRegex(ValueError, "missing mandatory"):
            inference.gating_verdict(spliced)

    # Kills the mutant that skips the registry-identity check.
    def test_refuses_a_registry_mismatch(self):
        report = self._report(*self._all_winning())
        spliced = dataclasses.replace(
            report, mandatory_benchmarks=report.mandatory_benchmarks[:-1],
        )
        with self.assertRaisesRegex(ValueError, "do not match the"):
            inference.gating_verdict(spliced)

    # Kills the mutant that keeps the last of two copies of one benchmark.
    def test_refuses_a_duplicate_mandatory_benchmark(self):
        report = self._report(*self._all_winning())
        spliced = dataclasses.replace(report, pairs=report.pairs + (report.pairs[0],))
        with self.assertRaisesRegex(ValueError, "repeats benchmark"):
            inference.gating_verdict(spliced)

    # Documents that the gate has no coverage floor: a mandatory pair that
    # reached 8 of the required origins still gates, and the counts are visible.
    def test_sparse_mandatory_coverage_exposes_paired_and_required_counts(self):
        frames, required, denominators = self._all_winning()
        total = len(required)
        kept = 8
        short = _replace_frame(
            frames, "xgboost", frames["xgboost"].iloc[:kept].copy(),
        )
        report = self._report(short, required, denominators)
        pair = _pair(report, "xgboost")
        self.assertEqual(pair.paired_observations, kept)
        self.assertEqual(pair.required_origins, total)
        verdict = inference.gating_verdict(report)
        self.assertIn(verdict.status, {"pass", "fail", "not_established"})
        named = self._named(verdict, "xgboost")
        self.assertEqual(named.paired_observations, kept)
        self.assertEqual(named.required_origins, total)
        for other in verdict.pairs:
            if other.benchmark_id != "xgboost":
                self.assertEqual(other.paired_observations, total, other.benchmark_id)
                self.assertEqual(other.required_origins, total, other.benchmark_id)


class DescriptiveHorizonTests(unittest.TestCase):
    """§5.1.15: h=12 reports a diagnostic p-value and never a significance claim."""

    BENCHMARKS: Final[tuple[str, ...]] = ("matched_random_walk", "sarima", "xgboost")

    def _report(self) -> inference.BatteryReport:
        frames, required, denominators = _design(12, self.BENCHMARKS)
        return _battery(
            frames, required, denominators, benchmarks=self.BENCHMARKS, horizon=12,
        )

    # Kills the mutant that calls a small h=12 p significant: the statistic and p
    # stay visible for disclosure, the label does not exist and the gate refuses.
    def test_a_small_h12_p_is_descriptive_and_never_significant(self):
        report = self._report()
        self.assertEqual(report.horizon, 12)
        self.assertFalse(report.synthetic)
        checked = 0
        for pair in report.pairs:
            for record in pair.statistics:
                self.assertEqual(record.horizon, 12)
                if record.status != "estimable":
                    continue
                checked += 1
                self.assertEqual(record.verdict, "descriptive", record.statistic)
                self.assertIsNone(record.significant, record.statistic)
                self.assertIsNotNone(record.p_value)
                self.assertIsNotNone(record.signed_statistic)
                self.assertTrue(math.isfinite(record.p_value))
                self.assertGreater(record.p_value, 0.0)
                self.assertLessEqual(record.p_value, 1.0)
                self.assertEqual(record.alpha, inference.ALPHA)
        self.assertEqual(checked, 5)
        gw = _record(_pair(report, "matched_random_walk"), "giacomini_white")
        self.assertLess(gw.p_value, inference.ALPHA)
        self.assertEqual(gw.verdict, "descriptive")
        self.assertIsNone(gw.significant)

    # Kills the mutant that lets a descriptive-horizon report reach the gate.
    def test_a_small_h12_p_does_not_pass_the_gate(self):
        report = self._report()
        with self.assertRaisesRegex(ValueError, "applies to h=6 only"):
            inference.gating_verdict(report)


# --------------------------------------------------------------------------- #
# Panel adapter fixture (plan §5.1.16-17)
# --------------------------------------------------------------------------- #

_STORED_PANEL_COLUMNS: Final[tuple[str, ...]] = (
    "model_id", "case", "arm", "config_id", "fold_id", "h", "origin",
    "target_value", "forecast", "scored",
)
_STORED_REFERENCE_COLUMNS: Final[tuple[str, ...]] = ("fold_id", "h", "scale")
_ADAPTER_BENCHMARKS: Final[tuple[str, ...]] = ("matched_random_walk", "sarima")
_ADAPTER_CASE: Final[str] = "baseline"
_ADAPTER_ARM: Final[str] = "full"
_ADAPTER_DIGEST: Final[str] = "a" * 64
_BENCHMARK_DIGEST: Final[str] = "b" * 64


def _stored_panel(
    base: pd.DataFrame,
    *,
    model_id: str,
    case: str,
    arm: str,
    forecast: NDArray[np.float64] | float,
    config_id: str = "cfg-0001",
    scored: bool = True,
) -> pd.DataFrame:
    """One panel in the shape ``write_panel`` persists: the design's rows plus a member's forecast."""
    rows = base.copy()
    rows["model_id"] = model_id
    rows["case"] = case
    rows["arm"] = arm
    rows["config_id"] = config_id
    rows["forecast"] = _as_values(forecast, len(rows))
    rows["scored"] = scored
    return rows.loc[:, list(_STORED_PANEL_COLUMNS)].reset_index(drop=True)


def _stored_reference(horizon: int, *, offset: float = 0.0) -> pd.DataFrame:
    """The MASE reference ``write_panel`` persists: one positive scale per (fold_id, h)."""
    rows = [(fold_id, horizon, 1.0 + offset * fold_id) for fold_id, _ in _FOLD_STARTS]
    return pd.DataFrame(rows, columns=list(_STORED_REFERENCE_COLUMNS))


def _panel_inputs(
    horizon: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The model panel, the benchmark panel, both references and the required origins.

    The baselines carry ``case="cpi_only"`` and ``arm="arm1"`` because that is how
    the common baselines are written, not because the comparison is scoped there.
    """
    base = _base_design(horizon)
    target = base["target_value"].to_numpy(dtype=np.float64)
    positions = np.arange(len(base), dtype=np.float64)
    model_panel = _stored_panel(
        base, model_id=_MODEL_ID, case=_ADAPTER_CASE, arm=_ADAPTER_ARM,
        forecast=target + 0.4 * np.sin(positions / 8.0),
    )
    benchmark_panel = pd.concat(
        [
            _stored_panel(
                base, model_id=benchmark_id, case="cpi_only", arm="arm1",
                forecast=target + 0.9 * np.sin(positions / 8.0 + 1.1 + 0.2 * offset),
            )
            for offset, benchmark_id in enumerate(_ADAPTER_BENCHMARKS)
        ],
        ignore_index=True,
    )
    required = base.loc[:, ["fold_id", "h", "origin"]].copy()
    return (
        model_panel,
        benchmark_panel,
        _stored_reference(horizon),
        _stored_reference(horizon),
        required,
    )


def _panel_manifest(
    period: str, *, digest: str = _ADAPTER_DIGEST, freeze: str | None = None,
) -> dict[str, object]:
    """A panel manifest's fields, including the ones the adapter never reads."""
    return {
        "period": period,
        "panel_digest": digest,
        "freeze_digest": freeze,
        "code_commit": "0" * 40,
    }


def _adapter_report(
    *,
    horizon: int = 6,
    period: str = "test",
    model_panel: pd.DataFrame | None = None,
    benchmark_panel: pd.DataFrame | None = None,
    model_reference: pd.DataFrame | None = None,
    benchmark_reference: pd.DataFrame | None = None,
    model_manifest: Mapping[str, object] | None = None,
    benchmark_manifest: Mapping[str, object] | None = None,
    benchmarks: Sequence[str] = _ADAPTER_BENCHMARKS,
    model_id: str = _MODEL_ID,
    case: str = _ADAPTER_CASE,
    arm: str = _ADAPTER_ARM,
) -> inference.BatteryReport:
    """One ``compare_panels`` call over the in-memory fixture, with named overrides."""
    default_model, default_benchmark, default_model_reference, default_benchmark_reference, required = (
        _panel_inputs(horizon)
    )
    return inference.compare_panels(
        default_model if model_panel is None else model_panel,
        default_benchmark if benchmark_panel is None else benchmark_panel,
        model_mase_reference=(
            default_model_reference if model_reference is None else model_reference
        ),
        benchmark_mase_reference=(
            default_benchmark_reference if benchmark_reference is None else benchmark_reference
        ),
        model_manifest=(
            _panel_manifest(period) if model_manifest is None else model_manifest
        ),
        benchmark_manifest=(
            _panel_manifest(period, digest=_BENCHMARK_DIGEST)
            if benchmark_manifest is None else benchmark_manifest
        ),
        model_id=model_id,
        benchmarks=benchmarks,
        horizon=horizon,
        required_origins=required,
        period=period,
        case=case,
        arm=arm,
    )


def _expected_fold_mase(
    panel: pd.DataFrame, *, horizon: int, scales: Mapping[tuple[int, int], float],
) -> tuple[tuple[int, float], ...]:
    """Per-fold MASE recomputed from the panel's own rows: fold MAE over that fold's scale.

    Rows marked ``scored=False`` are the rows ``evaluation.mase_score`` never sees,
    so they are the only ones excluded here.
    """
    scored = panel.loc[panel["scored"]] if "scored" in panel.columns else panel
    errors = (scored["target_value"] - scored["forecast"]).abs()
    return tuple(
        (
            int(fold),
            float(errors[scored["fold_id"] == fold].mean()) / float(scales[(int(fold), horizon)]),
        )
        for fold in sorted(set(scored["fold_id"].tolist()))
    )


def _assert_fold_mase(
    test: unittest.TestCase,
    actual: tuple[tuple[int, float], ...],
    expected: tuple[tuple[int, float], ...],
) -> None:
    """Every fold's MASE matches the independent recomputation."""
    test.assertEqual([fold for fold, _ in actual], [fold for fold, _ in expected])
    for (fold, value), (_, wanted) in zip(actual, expected):
        test.assertTrue(
            math.isclose(value, wanted, rel_tol=_REL_TOL),
            f"fold {fold}: {value!r} != {wanted!r}",
        )


class PanelAdapterTests(unittest.TestCase):
    """§5.1.16: the adapter projects, scopes, delegates and stamps provenance."""

    # Kills the mutant that reports the caller's scope instead of the panel's, or
    # forgets the panel identity the persisted record must carry.
    def test_report_carries_the_requested_scope_and_panel_provenance(self):
        report = _adapter_report()
        self.assertEqual(report.model_id, _MODEL_ID)
        self.assertEqual(report.case, _ADAPTER_CASE)
        self.assertEqual(report.arm, _ADAPTER_ARM)
        self.assertEqual(report.horizon, 6)
        self.assertEqual(report.period, "test")
        self.assertFalse(report.synthetic)
        self.assertEqual(report.alpha, inference.ALPHA)
        self.assertEqual(report.scope, "panel/test/baseline/full/h=6")
        provenance = dict(report.provenance)
        self.assertEqual(provenance["source"], "abacus_core.inference.compare")
        self.assertEqual(provenance["model_id"], _MODEL_ID)
        self.assertEqual(provenance["case"], _ADAPTER_CASE)
        self.assertEqual(provenance["arm"], _ADAPTER_ARM)
        self.assertEqual(provenance["period"], "test")
        self.assertEqual(provenance["horizon"], "6")
        self.assertEqual(provenance["model_panel_digest"], _ADAPTER_DIGEST)
        self.assertEqual(provenance["benchmark_panel_digest"], _BENCHMARK_DIGEST)
        self.assertEqual(provenance["model_panel_rows"], "108")
        self.assertEqual(provenance["benchmark_panel_rows"], "216")
        self.assertEqual(
            [key for key, _ in report.provenance],
            sorted(key for key, _ in report.provenance),
        )

    # Kills the mutant that hands compare the whole panel (or a re-derived frame)
    # instead of the five projected columns plus scored.
    def test_delegates_projected_frames_and_the_merged_reference(self):
        model_panel, benchmark_panel, model_reference, benchmark_reference, _ = _panel_inputs(6)
        with mock.patch.object(inference, "compare", wraps=inference.compare) as delegated:
            report = _adapter_report(
                model_panel=model_panel,
                benchmark_panel=benchmark_panel,
                model_reference=model_reference,
                benchmark_reference=benchmark_reference,
            )
        self.assertEqual(report.model_id, _MODEL_ID)
        frames, = delegated.call_args.args
        self.assertEqual(set(frames), {_MODEL_ID, *_ADAPTER_BENCHMARKS})
        columns = ["fold_id", "h", "origin", "target_value", "forecast", "scored"]
        sources = {
            _MODEL_ID: model_panel,
            _ADAPTER_BENCHMARKS[0]: benchmark_panel.loc[
                benchmark_panel["model_id"] == _ADAPTER_BENCHMARKS[0]
            ],
            _ADAPTER_BENCHMARKS[1]: benchmark_panel.loc[
                benchmark_panel["model_id"] == _ADAPTER_BENCHMARKS[1]
            ],
        }
        for member_id, source in sources.items():
            projected = frames[member_id]
            self.assertEqual(list(projected.columns), columns, member_id)
            pd.testing.assert_frame_equal(
                projected, source.loc[:, columns].reset_index(drop=True), check_exact=True,
            )
        keywords = delegated.call_args.kwargs
        self.assertEqual(keywords["model_id"], _MODEL_ID)
        self.assertEqual(tuple(keywords["benchmarks"]), _ADAPTER_BENCHMARKS)
        self.assertEqual(keywords["horizon"], 6)
        self.assertEqual(keywords["period"], "test")
        self.assertEqual(keywords["case"], _ADAPTER_CASE)
        self.assertEqual(keywords["arm"], _ADAPTER_ARM)
        self.assertEqual(
            keywords["mase_denominators"], {(0, 6): 1.0, (1, 6): 1.0, (2, 6): 1.0},
        )

    # Kills the mutant that projects the wrong columns, drops a fold or mixes the
    # members' targets: coverage and every fold's MASE come from the panel rows.
    def test_projected_arithmetic_matches_the_panel_rows(self):
        model_panel, benchmark_panel, model_reference, benchmark_reference, required = _panel_inputs(6)
        report = _adapter_report(
            model_panel=model_panel,
            benchmark_panel=benchmark_panel,
            model_reference=model_reference,
            benchmark_reference=benchmark_reference,
        )
        model_scales = {
            (int(fold), 6): float(scale)
            for fold, _, scale in model_reference.itertuples(index=False)
        }
        benchmark_scales = {
            (int(fold), 6): float(scale)
            for fold, _, scale in benchmark_reference.itertuples(index=False)
        }
        origins = _ORIGINS_PER_FOLD * len(_FOLD_STARTS)
        for benchmark_id in _ADAPTER_BENCHMARKS:
            pair = _pair(report, benchmark_id)
            self.assertEqual(pair.required_origins, len(required))
            self.assertEqual(pair.model_covered, origins)
            self.assertEqual(pair.benchmark_covered, origins)
            self.assertEqual(pair.paired_observations, origins)
            self.assertEqual(pair.missing_model_keys, 0)
            self.assertEqual(pair.missing_benchmark_keys, 0)
            _assert_fold_mase(
                self,
                pair.model_mase_per_fold,
                _expected_fold_mase(model_panel, horizon=6, scales=model_scales),
            )
            _assert_fold_mase(
                self,
                pair.benchmark_mase_per_fold,
                _expected_fold_mase(
                    benchmark_panel.loc[benchmark_panel["model_id"] == benchmark_id],
                    horizon=6,
                    scales=benchmark_scales,
                ),
            )

    # Kills the mutant that lets a smoke fixture pose as a test-period panel, or
    # that refuses the one mapping the plan registers. The placeholder scale of
    # 1.0 is deliberately accepted here: judging it belongs to the caller.
    def test_a_smoke_manifest_is_synthetic_and_never_test(self):
        smoke = _panel_manifest("smoke")
        report = _adapter_report(
            period="synthetic", model_manifest=smoke, benchmark_manifest=smoke,
        )
        self.assertEqual(report.period, "synthetic")
        self.assertTrue(report.synthetic)
        self.assertEqual(report.scope, "panel/synthetic/baseline/full/h=6")
        for requested in ("test", "validation"):
            with self.subTest(period=requested), self.assertRaisesRegex(
                ValueError, "maps to period 'synthetic' only",
            ):
                _adapter_report(
                    period=requested, model_manifest=smoke, benchmark_manifest=smoke,
                )

    # Kills the mutant that silently prefers one manifest's period.
    def test_disagreeing_manifest_periods_raise(self):
        with self.assertRaisesRegex(ValueError, "one comparison needs one period"):
            _adapter_report(
                model_manifest=_panel_manifest("test"),
                benchmark_manifest=_panel_manifest("validation"),
            )
        with self.assertRaisesRegex(ValueError, "must carry a panel period"):
            _adapter_report(model_manifest={"panel_digest": _ADAPTER_DIGEST})
        with self.assertRaisesRegex(ValueError, "must carry a panel period"):
            _adapter_report(
                model_manifest=_panel_manifest("test"), benchmark_manifest={},
            )
        with self.assertRaisesRegex(ValueError, "they must agree"):
            _adapter_report(
                period="validation",
                model_manifest=_panel_manifest("test"),
                benchmark_manifest=_panel_manifest("test"),
            )
        with self.assertRaisesRegex(ValueError, "they must agree"):
            _adapter_report(
                period="synthetic",
                model_manifest=_panel_manifest("validation"),
                benchmark_manifest=_panel_manifest("validation"),
            )

    # Kills the mutant that compares whatever model the panel happens to hold.
    def test_wrong_model_id_raises(self):
        model_panel, *_ = _panel_inputs(6)
        wrong_panel = model_panel.assign(model_id="another_model")
        with self.assertRaisesRegex(ValueError, r"carries model_id value\(s\)"):
            _adapter_report(model_panel=wrong_panel)
        with self.assertRaisesRegex(ValueError, r"carries model_id value\(s\)"):
            _adapter_report(model_id="another_model")
        mixed = pd.concat([model_panel, wrong_panel.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, r"carries model_id value\(s\)"):
            _adapter_report(model_panel=mixed)

    # Kills the mutant that accepts a panel from another case or arm.
    def test_wrong_case_or_arm_raises(self):
        model_panel, *_ = _panel_inputs(6)
        with self.assertRaisesRegex(ValueError, r"carries case value\(s\)"):
            _adapter_report(model_panel=model_panel.assign(case="other_case"))
        with self.assertRaisesRegex(ValueError, r"carries arm value\(s\)"):
            _adapter_report(model_panel=model_panel.assign(arm="other_arm"))
        patched = model_panel.copy()
        patched.loc[patched.index[0], "case"] = "other_case"
        with self.assertRaisesRegex(ValueError, r"carries case value\(s\)"):
            _adapter_report(model_panel=patched)

    # Kills the mutant that treats the baselines' cpi_only/arm1 rows as a scope
    # mismatch: that spelling is a writer convention, not the comparison's scope.
    def test_benchmark_case_and_arm_are_ignored(self):
        _, benchmark_panel, *_ = _panel_inputs(6)
        self.assertEqual(set(benchmark_panel["case"]), {"cpi_only"})
        self.assertEqual(set(benchmark_panel["arm"]), {"arm1"})
        report = _adapter_report()
        self.assertEqual(report.case, _ADAPTER_CASE)
        self.assertEqual(report.arm, _ADAPTER_ARM)
        self.assertEqual(len(report.pairs), len(_ADAPTER_BENCHMARKS))

    # Kills the mutant that silently compares a subset or ignores an unknown id.
    def test_missing_or_extra_benchmark_ids_raise(self):
        model_panel, benchmark_panel, *_ = _panel_inputs(6)
        fewer = benchmark_panel.loc[benchmark_panel["model_id"] != "sarima"]
        with self.assertRaisesRegex(ValueError, "expected exactly"):
            _adapter_report(model_panel=model_panel, benchmark_panel=fewer)
        extra = pd.concat(
            [
                benchmark_panel,
                benchmark_panel.loc[benchmark_panel["model_id"] == "sarima"].assign(
                    model_id="bridge",
                ),
            ],
            ignore_index=True,
        )
        with self.assertRaisesRegex(ValueError, "expected exactly"):
            _adapter_report(model_panel=model_panel, benchmark_panel=extra)
        with self.assertRaisesRegex(ValueError, "expected exactly"):
            _adapter_report(
                model_panel=model_panel,
                benchmark_panel=benchmark_panel,
                benchmarks=("sarima",),
            )

    # Kills the mutant that averages a disagreement, or compares the scales with a
    # tolerance: a shared key carries exactly one number, bit for bit.
    def test_shared_scales_must_be_exactly_equal(self):
        report = _adapter_report()
        self.assertEqual(len(report.pairs), len(_ADAPTER_BENCHMARKS))
        benchmark_reference = _stored_reference(6)
        disagreeing = benchmark_reference.copy()
        disagreeing.loc[disagreeing["fold_id"] == 1, "scale"] = 1.5
        with self.assertRaisesRegex(ValueError, "differs between the panels"):
            _adapter_report(benchmark_reference=disagreeing)
        near = benchmark_reference.copy()
        near.loc[near["fold_id"] == 1, "scale"] = 1.0 + 1e-12
        with self.assertRaisesRegex(ValueError, "differs between the panels"):
            _adapter_report(benchmark_reference=near)

    # Kills the mutant that requires the two references to cover the same folds.
    def test_different_reference_key_sets_use_the_union(self):
        model_reference = _stored_reference(6).loc[lambda frame: frame["fold_id"] != 2]
        model_reference = model_reference.assign(scale=[0.5, 2.0])
        benchmark_reference = _stored_reference(6).loc[lambda frame: frame["fold_id"] != 0]
        benchmark_reference = benchmark_reference.assign(scale=[2.0, 8.0])
        self.assertEqual(sorted(model_reference["fold_id"].tolist()), [0, 1])
        self.assertEqual(sorted(benchmark_reference["fold_id"].tolist()), [1, 2])
        report = _adapter_report(
            model_reference=model_reference, benchmark_reference=benchmark_reference,
        )
        model_panel, benchmark_panel, *_ = _panel_inputs(6)
        union = {(0, 6): 0.5, (1, 6): 2.0, (2, 6): 8.0}
        for benchmark_id in _ADAPTER_BENCHMARKS:
            pair = _pair(report, benchmark_id)
            _assert_fold_mase(
                self,
                pair.model_mase_per_fold,
                _expected_fold_mase(model_panel, horizon=6, scales=union),
            )
            _assert_fold_mase(
                self,
                pair.benchmark_mase_per_fold,
                _expected_fold_mase(
                    benchmark_panel.loc[benchmark_panel["model_id"] == benchmark_id],
                    horizon=6,
                    scales=union,
                ),
            )

    # Kills the mutant that records one digest twice or drops the benchmark's.
    def test_both_panel_digests_are_recorded_and_may_differ(self):
        model_digest = "1" * 64
        benchmark_digest = "2" * 64
        report = _adapter_report(
            model_manifest=_panel_manifest("test", digest=model_digest),
            benchmark_manifest=_panel_manifest("test", digest=benchmark_digest),
        )
        self.assertNotEqual(model_digest, benchmark_digest)
        provenance = dict(report.provenance)
        self.assertEqual(provenance["model_panel_digest"], model_digest)
        self.assertEqual(provenance["benchmark_panel_digest"], benchmark_digest)


class PanelAdapterFreezeTests(unittest.TestCase):
    """§5.1.17: each freeze is trusted separately and ``scored`` passes through."""

    # Kills the mutant that compares the model freeze digest with the benchmark
    # freeze digest: they name different freezes and are legitimately unequal.
    def test_two_freeze_digests_are_never_compared(self):
        model_freeze = "1" * 64
        benchmark_freeze = "2" * 64
        report = _adapter_report(
            model_manifest=_panel_manifest("test", freeze=model_freeze),
            benchmark_manifest=_panel_manifest(
                "test", digest=_BENCHMARK_DIGEST, freeze=benchmark_freeze,
            ),
        )
        self.assertNotEqual(model_freeze, benchmark_freeze)
        self.assertEqual(report.period, "test")
        self.assertEqual(len(report.pairs), len(_ADAPTER_BENCHMARKS))
        self.assertEqual(
            {key for key, _ in report.provenance if "freeze" in key}, set(),
        )

    # Kills the mutant that lets a zero, negative, NaN or infinite scale become a
    # MASE denominator, and the one that validates only one of the two tables.
    # An infinite scale is refused by the numeric-column guard, which keeps an
    # overflow out of every numeric column and names the row; the rest are refused
    # by the scale check itself.
    def test_non_finite_or_non_positive_reference_scales_raise(self):
        for bad, message in (
            (0.0, "finite and strictly positive"),
            (-1.0, "finite and strictly positive"),
            (float("nan"), "finite and strictly positive"),
            (float("inf"), r"column 'scale' holds an infinite value"),
            (float("-inf"), r"column 'scale' holds an infinite value"),
        ):
            with self.subTest(scale=bad):
                reference = _stored_reference(6)
                reference.loc[reference["fold_id"] == 1, "scale"] = bad
                with self.assertRaisesRegex(ValueError, message):
                    _adapter_report(model_reference=reference)
                with self.assertRaisesRegex(ValueError, message):
                    _adapter_report(benchmark_reference=reference)

    # Kills the mutant that drops ``scored`` and re-infers scoreability from
    # finiteness: an unscored row leaves the arithmetic even though its target and
    # forecast are finite, and dropping the column makes the same row scoreable.
    def test_an_unscored_row_changes_coverage_but_not_the_arithmetic(self):
        model_panel, benchmark_panel, model_reference, benchmark_reference, _ = _panel_inputs(6)
        excluded = model_panel.copy()
        excluded.loc[excluded.index[0], "scored"] = False
        self.assertTrue(math.isfinite(excluded.loc[0, "target_value"]))
        self.assertTrue(math.isfinite(excluded.loc[0, "forecast"]))
        report = _adapter_report(
            model_panel=excluded,
            benchmark_panel=benchmark_panel,
            model_reference=model_reference,
            benchmark_reference=benchmark_reference,
        )
        pair = _pair(report, _ADAPTER_BENCHMARKS[0])
        self.assertEqual(pair.model_covered, len(excluded) - 1)
        self.assertEqual(pair.paired_observations, len(excluded) - 1)
        self.assertEqual(pair.model_own_coverage, len(excluded) - 1)
        self.assertEqual(_record(pair, "giacomini_white").n_obs, len(excluded) - 1)
        scales = {
            (int(fold), 6): float(scale)
            for fold, _, scale in model_reference.itertuples(index=False)
        }
        _assert_fold_mase(
            self,
            pair.model_mase_per_fold,
            _expected_fold_mase(excluded, horizon=6, scales=scales),
        )

        without = excluded.drop(columns=["scored"])
        inferred = _adapter_report(
            model_panel=without,
            benchmark_panel=benchmark_panel,
            model_reference=model_reference,
            benchmark_reference=benchmark_reference,
        )
        inferred_pair = _pair(inferred, _ADAPTER_BENCHMARKS[0])
        self.assertEqual(inferred_pair.model_covered, len(without))
        self.assertEqual(inferred_pair.paired_observations, len(without))
        _assert_fold_mase(
            self,
            inferred_pair.model_mase_per_fold,
            _expected_fold_mase(without, horizon=6, scales=scales),
        )
        self.assertNotEqual(pair.model_mase_per_fold, inferred_pair.model_mase_per_fold)


if __name__ == "__main__":
    unittest.main()
