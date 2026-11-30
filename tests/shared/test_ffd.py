"""Arm 2: MLDP fractional differencing and the D-110 determination (Tasks 3.1.5, 3.4.1 (ext)).

Every expectation here is a rule D-110 fixes, applied to seeded or hand-built
series: the operator is ``w_0 = 1``, ``w_k = -w_{k-1}(d - k + 1)/k`` truncated
below ``tau``; the ADF call is ``arm1_determination``'s own
``adfuller(x, regression="c", maxlag=12, autolag="AIC")`` with the ``p < 0.05``
rule; and the search is A-6.3's steps 1-3 over the frozen grid.

One expectation needs stating plainly.  A pure random walk does **not** reach a
natural ``d`` of 1 under this rule: ``FFD(d)`` of an ``I(1)`` series is ``I(1-d)``
with ``1-d > 0``, which is mean-reverting, and the ADF detects it â€” so the
smallest rejecting ``d`` is below 1 in any sample long enough to test the top of
the grid.  The ``d = 1`` branch is therefore covered by the series D-110 also
has to handle: one where no grid point rejects at all, which takes the step 3
fallback.  :meth:`DeterminationTests.test_a_random_walk_does_not_reach_natural_d_one`
records the measured value rather than asserting the expectation that fails.
"""
import unittest

import numpy as np
import pandas as pd

from abacus_core.tuning.ffd import (
    ADF_MIN_OBSERVATIONS,
    ARM1_INFLATION_SERIES,
    D_GRID,
    FREEZE_SCHEMA,
    FREEZE_WINDOW_MONTHS,
    L_MAX,
    MIN_HISTORY_MONTHS,
    TAU,
    absent_series,
    adf_rejects,
    apply_arm2,
    arm2_determination,
    extend_walk_panel,
    ffd_series,
    ffd_weights,
    invert_ffd_step,
    natural_determination,
    pi_h_from_log,
    walk_arm2_h1,
)

SEED = 20221126
MONTHS = 120
SHORT_MONTHS = 60
PERSISTENT_MONTHS = 240
FALLBACK_MONTHS = 300

#: D-110's recorded ``l*`` values for the five grid points it names.
D110_BURN_IN = {0.05: 362, 0.5: 200, 0.7: 97, 0.75: 79, 0.95: 25}


def months(periods: int) -> pd.PeriodIndex:
    """A continuous monthly index starting 1990-01, the repository's own start."""
    return pd.period_range("1990-01", periods=periods, freq="M")


def white_noise(periods: int, seed: int, name: str) -> pd.Series:
    """A stationary level: the ADF rejects it at ``d = 0``."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(size=periods), index=months(periods), name=name)


def random_walk(periods: int, seed: int, name: str) -> pd.Series:
    """An ``I(1)`` level: the ADF does not reject it at ``d = 0``."""
    rng = np.random.default_rng(seed)
    return pd.Series(np.cumsum(rng.normal(size=periods)), index=months(periods), name=name)


def persistent(periods: int, seed: int, name: str) -> pd.Series:
    """A long-memory level: the cumulative sum of a stationary ``AR(1)`` at 0.8."""
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=periods)
    ar = np.zeros(periods)
    for t in range(1, periods):
        ar[t] = 0.8 * ar[t - 1] + shocks[t]
    return pd.Series(np.cumsum(ar), index=months(periods), name=name)


def twice_integrated(periods: int, seed: int, name: str) -> pd.Series:
    """An ``I(2)`` level: no grid point rejects, so the step 3 fallback applies."""
    rng = np.random.default_rng(seed)
    return pd.Series(np.cumsum(np.cumsum(rng.normal(size=periods))), index=months(periods), name=name)


def floor_panel() -> tuple[pd.DataFrame, dict[str, bool]]:
    """One 120-month panel: stationary, random walk, below the floor, and the target."""
    short = white_noise(MONTHS, SEED + 3, "SHORT")
    short.iloc[:SHORT_MONTHS] = np.nan
    panel = pd.DataFrame(
        {
            "CPI": white_noise(MONTHS, SEED, "CPI"),
            "RW": random_walk(MONTHS, SEED + 1, "RW"),
            "SHORT": short,
            "TARGET": white_noise(MONTHS, SEED + 2, "TARGET"),
        },
        index=months(MONTHS),
    )
    return panel, {"CPI": True, "RW": True, "SHORT": True, "TARGET": False}


class OperatorTests(unittest.TestCase):
    """The MLDP operator: weights, burn-in, and the two Invariant 13 endpoints."""

    def setUp(self) -> None:
        rng = np.random.default_rng(SEED)
        self.values = pd.Series(
            np.round(rng.normal(size=MONTHS), 6), index=months(MONTHS), name="X"
        )

    def test_invariant_13_the_d_one_operator_is_the_first_difference(self) -> None:
        transformed = ffd_series(self.values, 1.0)
        self.assertEqual(len(ffd_weights(1.0)) - 1, 2)
        self.assertTrue(transformed.iloc[:2].isna().all())
        pd.testing.assert_series_equal(
            transformed.iloc[2:], self.values.diff(1).iloc[2:], check_exact=True
        )

    def test_invariant_13_the_d_zero_operator_is_the_identity(self) -> None:
        transformed = ffd_series(self.values, 0.0)
        self.assertEqual(len(ffd_weights(0.0)) - 1, 1)
        self.assertTrue(bool(pd.isna(transformed.iloc[0])))
        pd.testing.assert_series_equal(transformed.iloc[1:], self.values.iloc[1:], check_exact=True)

    def test_weights_reproduce_the_hand_computed_half_expansion(self) -> None:
        weights = ffd_weights(0.5)
        self.assertEqual(weights[:5], (1.0, -0.5, -0.125, -0.0625, -0.0390625))

    def test_the_burn_in_reproduces_the_lengths_d110_records(self) -> None:
        self.assertEqual(ffd_weights(1.0), (1.0, -1.0, 0.0))
        self.assertEqual(ffd_weights(0.0), (1.0, -0.0))
        for d, expected in D110_BURN_IN.items():
            self.assertEqual(len(ffd_weights(d)) - 1, expected, f"l*({d})")

    def test_every_grid_point_terminates_below_tau(self) -> None:
        self.assertEqual(len(D_GRID), 21)
        self.assertEqual(D_GRID[0], 0.0)
        self.assertEqual(D_GRID[-1], 1.0)
        for d in D_GRID:
            weights = ffd_weights(d)
            self.assertLess(abs(weights[-1]), TAU, f"d = {d}")
            self.assertGreaterEqual(abs(weights[-2]), TAU, f"d = {d}")

    def test_a_d_outside_the_grid_raises(self) -> None:
        for d in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                ffd_weights(d)
            with self.assertRaises(ValueError):
                ffd_series(self.values, d)

    def test_the_value_at_t_does_not_move_when_later_data_are_deleted(self) -> None:
        full = ffd_series(self.values, 0.95)
        head = ffd_series(self.values.iloc[:60], 0.95)
        self.assertTrue(np.isfinite(head.iloc[-1]))
        pd.testing.assert_series_equal(full.iloc[:60], head, check_exact=True)

    def test_the_first_l_rows_are_nan_and_row_l_is_finite(self) -> None:
        burn_in = len(ffd_weights(0.95)) - 1
        transformed = ffd_series(self.values, 0.95)
        self.assertEqual(burn_in, 25)
        self.assertTrue(transformed.iloc[:burn_in].isna().all())
        self.assertTrue(np.isfinite(transformed.iloc[burn_in]))
        self.assertTrue(transformed.index.equals(self.values.index))

    def test_an_interior_nan_propagates_for_l_rows(self) -> None:
        values = self.values.copy()
        values.iloc[90] = np.nan
        transformed = ffd_series(values, 0.95)
        self.assertTrue(transformed.iloc[90:116].isna().all())
        self.assertTrue(np.isfinite(transformed.iloc[116]))
        self.assertTrue(np.isfinite(transformed.iloc[89]))


class AdfDecisionTests(unittest.TestCase):
    """The ADF half, mirroring ``arm1_determination``'s call and its two readings."""

    def test_a_random_walk_is_not_rejected_in_levels_but_is_in_differences(self) -> None:
        walk = random_walk(MONTHS, SEED, "RW")
        self.assertIs(adf_rejects(walk), False)
        self.assertIs(adf_rejects(walk.diff(1)), True)

    def test_a_stationary_ar_one_is_rejected_in_levels(self) -> None:
        rng = np.random.default_rng(SEED)
        shocks = rng.normal(size=200)
        ar = np.zeros(200)
        for t in range(1, 200):
            ar[t] = 0.3 * ar[t - 1] + shocks[t]
        self.assertIs(adf_rejects(pd.Series(ar, name="AR1")), True)

    def test_a_constant_series_raises(self) -> None:
        with self.assertRaises(ValueError):
            adf_rejects(pd.Series([2.0] * 60, name="CONST"))

    def test_fewer_than_the_observation_floor_is_infeasible(self) -> None:
        self.assertIsNone(adf_rejects(pd.Series(np.arange(27, dtype=float), name="SHORT")))

    def test_an_interior_gap_raises(self) -> None:
        values = pd.Series(np.arange(60, dtype=float), name="GAP")
        values.iloc[40] = np.nan
        with self.assertRaises(ValueError):
            adf_rejects(values)


class DeterminationTests(unittest.TestCase):
    """The two passes of A-6.3 steps 1-3 on seeded panels."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.panel, cls.eligible = floor_panel()
        cls.document = arm2_determination(cls.panel, eligible=cls.eligible)
        cls.series = cls.document["series"]
        assert isinstance(cls.series, dict)
        cls.long_memory = arm2_determination(
            pd.DataFrame({"LM": persistent(PERSISTENT_MONTHS, SEED + 4, "LM")}),
            eligible={"LM": True},
        )["series"]["LM"]
        cls.fallback = arm2_determination(
            pd.DataFrame({"I2": twice_integrated(FALLBACK_MONTHS, SEED + 5, "I2")}),
            eligible={"I2": True},
        )["series"]["I2"]

    def entry(self, name: str) -> dict[str, object]:
        entry = self.series[name]
        assert isinstance(entry, dict)
        return entry

    def test_a_stationary_level_lands_at_d_zero(self) -> None:
        cpi = self.entry("CPI")
        self.assertEqual(cpi["reason"], "ok")
        self.assertEqual(cpi["natural_d"], 0.0)
        self.assertEqual(cpi["natural_l"], 1)
        self.assertEqual(cpi["d"], 0.0)
        self.assertEqual(cpi["l"], 1)
        self.assertFalse(cpi["cap_binding"])

    def test_a_random_walk_does_not_reach_natural_d_one(self) -> None:
        # Measured, not assumed: FFD(d < 1) of an I(1) level is mean-reverting and the
        # ADF rejects it, so the natural d sits below 1 on every sample long enough to
        # test the top of the grid (0.75 here, 0.35 at 600 months).
        walk = self.entry("RW")
        self.assertEqual(walk["natural_d"], 0.75)
        self.assertEqual(walk["natural_l"], 79)
        self.assertLess(float(walk["natural_d"]), 1.0)

    def test_a_persistent_series_lands_strictly_between_zero_and_one(self) -> None:
        self.assertEqual(self.long_memory["reason"], "ok")
        self.assertGreater(float(self.long_memory["natural_d"]), 0.0)
        self.assertLess(float(self.long_memory["natural_d"]), 1.0)
        # DU-014's L_max=92 rejects d=0.65 (l*=125) and binds this fixture to 0.95.
        self.assertEqual(self.long_memory["natural_d"], 0.65)
        self.assertGreater(int(self.long_memory["natural_l"]), L_MAX)
        self.assertTrue(self.long_memory["cap_binding"])
        self.assertEqual(self.long_memory["d"], 0.95)
        self.assertLessEqual(int(self.long_memory["l"]), L_MAX)

    def test_a_series_where_nothing_rejects_takes_the_d_one_fallback(self) -> None:
        self.assertEqual(self.fallback["reason"], "ok")
        self.assertEqual(self.fallback["natural_d"], 1.0)
        self.assertEqual(self.fallback["natural_l"], 2)
        self.assertEqual(self.fallback["d"], 1.0)
        self.assertEqual(self.fallback["l"], 2)
        self.assertFalse(self.fallback["cap_binding"])
        self.assertEqual(len(self.fallback["adf_p"]), len(D_GRID) - len(self.fallback["infeasible"]))

    def test_a_series_below_the_history_floor_is_not_searched(self) -> None:
        short = self.entry("SHORT")
        self.assertEqual(short["reason"], "below_floor")
        self.assertEqual(short["history_months"], SHORT_MONTHS)
        self.assertLess(short["history_months"], MIN_HISTORY_MONTHS)
        self.assertEqual((short["d"], short["l"]), (1.0, 2))
        self.assertEqual((short["natural_d"], short["natural_l"]), (1.0, 2))
        self.assertEqual(short["feasible"], [])
        self.assertEqual(short["infeasible"], [])
        self.assertEqual(short["adf_p"], {})
        self.assertEqual(short["feasible_range"], [None, None])

    def test_headline_cpi_stays_at_arm1_inflation(self) -> None:
        index = months(MONTHS)
        levels = pd.DataFrame({"CPIAUCNS": white_noise(MONTHS, SEED, "CPIAUCNS")}, index=index)
        document = arm2_determination(levels, eligible={"CPIAUCNS": True})
        entry = document["series"]["CPIAUCNS"]
        self.assertEqual(ARM1_INFLATION_SERIES, ("CPIAUCNS",))
        self.assertEqual(entry["reason"], "inflation_representation")
        self.assertTrue(entry["eligible"])
        self.assertEqual((entry["d"], entry["l"]), (1.0, 2))
        self.assertEqual(entry["adf_p"], {})
        self.assertEqual(document["headline"]["below_one"], 0)
        arm1 = levels.diff(1)
        held = apply_arm2(
            levels,
            arm1,
            {"series": {"CPIAUCNS": {"eligible": True, "d": 0.0, "l": 1}}},
        )
        pd.testing.assert_frame_equal(held, arm1, check_exact=True)

    def test_an_ineligible_series_is_not_searched(self) -> None:
        target = self.entry("TARGET")
        self.assertEqual(target["reason"], "ineligible")
        self.assertFalse(target["eligible"])
        self.assertEqual((target["d"], target["l"]), (1.0, 2))
        self.assertEqual(target["adf_p"], {})

    def test_infeasible_grid_points_are_recorded_and_never_raise(self) -> None:
        walk = self.entry("RW")
        infeasible = walk["infeasible"]
        self.assertIn(0.05, infeasible)
        self.assertIn(0.5, infeasible)
        self.assertNotIn(0.05, walk["feasible"])
        self.assertNotIn("0.05", walk["adf_p"])
        self.assertEqual(len(walk["feasible"]) + len(infeasible), len(D_GRID))
        self.assertEqual(walk["feasible_range"], [min(walk["feasible"]), max(walk["feasible"])])

    def test_l_max_is_the_du014_ceiling(self) -> None:
        self.assertEqual(FREEZE_WINDOW_MONTHS, 120)
        self.assertEqual(ADF_MIN_OBSERVATIONS, 28)
        self.assertEqual(L_MAX, 92)
        self.assertEqual(self.document["l_max"], float(L_MAX))
        searched = [
            self.entry(name)["natural_l"] for name in self.eligible if self.eligible[name]
            and self.entry(name)["reason"] == "ok"
        ]
        self.assertEqual(sorted(searched), [1, 79])
        self.assertGreater(D110_BURN_IN[0.7], L_MAX)
        self.assertLessEqual(D110_BURN_IN[0.75], L_MAX)
        self.assertEqual(len(ffd_weights(0.7)) - 1, D110_BURN_IN[0.7])
        self.assertEqual(len(ffd_weights(0.75)) - 1, D110_BURN_IN[0.75])

    def test_the_cap_does_not_bind_at_d_zero_point_seven_five(self) -> None:
        walk = self.entry("RW")
        self.assertEqual(walk["natural_d"], 0.75)
        self.assertEqual(walk["natural_l"], D110_BURN_IN[0.75])
        self.assertLessEqual(walk["natural_l"], L_MAX)
        self.assertFalse(walk["cap_binding"])
        self.assertEqual(walk["d"], 0.75)
        self.assertLessEqual(walk["l"], float(self.document["l_max"]))

    def test_the_headline_counts_what_the_entries_record(self) -> None:
        headline = self.document["headline"]
        assert isinstance(headline, dict)
        self.assertEqual(headline["eligible"], 3)
        self.assertEqual(headline["below_one"], 2)
        self.assertEqual(headline["predictors"], 3)
        self.assertEqual(headline["cap_rejected_every_d"], 0)
        self.assertEqual(sorted(headline["feasible_range"]), ["CPI", "RW"])

    def test_the_document_carries_its_schema_and_rule(self) -> None:
        self.assertEqual(self.document["schema"], FREEZE_SCHEMA)
        self.assertEqual(self.document["tau"], TAU)
        self.assertEqual(self.document["grid"], list(D_GRID))
        rule = self.document["rule"]
        assert isinstance(rule, str)
        self.assertIn("A-6.3", rule)
        self.assertIn("DU-014", rule)
        self.assertTrue(rule.endswith("."))

    def test_natural_determination_records_every_testable_d(self) -> None:
        result = natural_determination(self.panel["SHORT"].dropna())
        self.assertEqual(result["history_months"], SHORT_MONTHS)
        self.assertEqual(result["natural_d"], 0.0)
        self.assertEqual(result["natural_l"], 1)
        self.assertEqual(result["feasible"], (0.0, 0.95, 1.0))
        self.assertEqual(
            result["infeasible"],
            tuple(d for d in D_GRID if d not in (0.0, 0.95, 1.0)),
        )
        self.assertEqual(sorted(result["adf_p"]), [0.0, 0.95, 1.0])
        self.assertLess(result["adf_p"][0.0], 0.05)

    def test_eligible_must_cover_exactly_the_columns(self) -> None:
        with self.assertRaises(ValueError):
            arm2_determination(self.panel, eligible={"CPI": True, "RW": True})
        with self.assertRaises(ValueError):
            arm2_determination(self.panel, eligible={**self.eligible, "EXTRA": True})


class ApplicationTests(unittest.TestCase):
    """``apply_arm2``: only an eligible ``d < 1`` column moves, everything else is Arm 1's."""

    def setUp(self) -> None:
        rng = np.random.default_rng(SEED + 6)
        index = months(60)
        self.levels = pd.DataFrame(
            {
                "CPI": rng.normal(size=60),
                "RW": rng.normal(size=60),
                "SHORT": rng.normal(size=60),
                "TARGET": rng.normal(size=60),
            },
            index=index,
        )
        self.arm1 = self.levels.diff(1)
        self.mixed = {
            "series": {
                "CPI": {"eligible": True, "d": 0.0, "l": 1},
                "RW": {"eligible": True, "d": 0.95, "l": 25},
                "SHORT": {"eligible": True, "d": 1.0, "l": 2},
                "TARGET": {"eligible": False, "d": 0.5, "l": 200},
            }
        }

    def test_an_all_d_one_config_returns_arm_one_bit_for_bit(self) -> None:
        config = {"series": {name: {"eligible": True, "d": 1.0, "l": 2} for name in self.levels}}
        result = apply_arm2(self.levels, self.arm1, config)
        pd.testing.assert_frame_equal(result, self.arm1, check_exact=True)

    def test_only_an_eligible_series_below_one_is_transformed(self) -> None:
        result = apply_arm2(self.levels, self.arm1, self.mixed)
        pd.testing.assert_series_equal(
            result["CPI"], ffd_series(self.levels["CPI"], 0.0), check_exact=True
        )
        pd.testing.assert_series_equal(
            result["RW"], ffd_series(self.levels["RW"], 0.95), check_exact=True
        )
        pd.testing.assert_frame_equal(result[["SHORT", "TARGET"]], self.arm1[["SHORT", "TARGET"]],
                                      check_exact=True)
        self.assertFalse(result["RW"].equals(self.arm1["RW"]))

    def test_d_star_zero_replaces_a_diff_column_with_the_represented_level(self) -> None:
        identity = ffd_series(self.levels["CPI"], 0.0)
        self.assertTrue(bool(pd.isna(identity.iloc[0])))
        pd.testing.assert_series_equal(
            identity.iloc[1:], self.levels["CPI"].iloc[1:], check_exact=True
        )
        result = apply_arm2(self.levels, self.arm1, self.mixed)
        pd.testing.assert_series_equal(result["CPI"], identity, check_exact=True)
        self.assertFalse(result["CPI"].iloc[1:].equals(self.arm1["CPI"].iloc[1:]))
        pd.testing.assert_series_equal(
            self.arm1["CPI"].iloc[1:], self.levels["CPI"].diff(1).iloc[1:], check_exact=True
        )

    def test_the_inputs_are_not_mutated(self) -> None:
        levels = self.levels.copy(deep=True)
        arm1 = self.arm1.copy(deep=True)
        apply_arm2(self.levels, self.arm1, self.mixed)
        pd.testing.assert_frame_equal(self.levels, levels, check_exact=True)
        pd.testing.assert_frame_equal(self.arm1, arm1, check_exact=True)

    def test_a_mismatched_index_raises(self) -> None:
        with self.assertRaises(ValueError):
            apply_arm2(self.levels, self.arm1.iloc[:-1], self.mixed)

    def test_a_mismatched_column_set_raises(self) -> None:
        with self.assertRaises(ValueError):
            apply_arm2(self.levels, self.arm1.rename(columns={"RW": "WALK"}), self.mixed)

    def test_a_column_missing_from_the_config_raises(self) -> None:
        config = {"series": {name: entry for name, entry in self.mixed["series"].items()
                             if name != "RW"}}
        with self.assertRaises(ValueError):
            apply_arm2(self.levels, self.arm1, config)


class AbsenceTests(unittest.TestCase):
    """The A-5/PR-4.5 trigger, D-046's reading of it."""

    def setUp(self) -> None:
        start = pd.Period("1990-01", freq="M")
        self.starts = {"A": start, "B": start, "C": start, "Z": start}
        self.config = {
            "series": {
                "Z": {"eligible": True, "d": 0.5, "l": 200},
                "A": {"eligible": True, "d": 0.5, "l": 200},
                "B": {"eligible": True, "d": 1.0, "l": 2},
                "C": {"eligible": False, "d": 0.5, "l": 200},
            }
        }
        self.boundary = start + 200

    def test_the_boundary_month_is_not_absent(self) -> None:
        self.assertEqual(absent_series(self.config, self.starts, self.boundary), ())

    def test_one_month_earlier_is_absent(self) -> None:
        self.assertEqual(absent_series(self.config, self.starts, self.boundary - 1), ("A", "Z"))

    def test_a_d_one_series_is_never_absent(self) -> None:
        far_before = pd.Period("1980-01", freq="M")
        self.assertEqual(absent_series(self.config, self.starts, far_before), ("A", "Z"))

    def test_the_result_is_sorted(self) -> None:
        result = absent_series(self.config, self.starts, self.boundary - 1)
        self.assertEqual(result, tuple(sorted(result)))
        self.assertEqual(result, ("A", "Z"))


class WarmupTests(unittest.TestCase):
    """STOP-4: FFD burn-in must not NaN a present series' training rows.

    Granger ``z`` and the ST-GNN node-feature frame both call ``apply_arm2`` on
    the as-of history from 1990.  A test-fold training window starts around
    2000-01, 120 months later; ``l*(0.8) = 64``, so that window is past the
    burn-in.  The second test is the failure the 1990 history exists to
    prevent: a frame that starts at the training window leaves the first
    ``l*`` training rows NaN, which D-038 would then drop.
    """

    D = 0.8

    def test_a_1990_history_leaves_the_2000_training_window_finite(self) -> None:
        l_star = len(ffd_weights(self.D)) - 1
        index = months(240)
        rng = np.random.default_rng(SEED)
        levels = pd.DataFrame(
            {"X": rng.normal(size=len(index)).cumsum(), "Y": rng.normal(size=len(index))},
            index=index,
        )
        arm1 = levels.diff(1)
        config = {
            "series": {
                "X": {"eligible": True, "d": self.D, "l": l_star},
                "Y": {"eligible": True, "d": 1.0, "l": 2},
            }
        }
        result = apply_arm2(levels, arm1, config)
        train_start = pd.Period("2000-01", freq="M")
        self.assertGreater(int((index < train_start).sum()), l_star)
        train = result.loc[train_start:]
        self.assertTrue(train["X"].notna().all())
        self.assertTrue(np.isfinite(train["X"].to_numpy(dtype=float)).all())
        self.assertTrue(train["Y"].iloc[1:].notna().all())

    def test_a_history_that_starts_at_the_training_window_nans_the_burn_in(self) -> None:
        l_star = len(ffd_weights(self.D)) - 1
        index = pd.period_range("2000-01", periods=120, freq="M")
        rng = np.random.default_rng(SEED)
        levels = pd.DataFrame({"X": rng.normal(size=len(index)).cumsum()}, index=index)
        config = {"series": {"X": {"eligible": True, "d": self.D, "l": l_star}}}
        result = apply_arm2(levels, levels.diff(1), config)["X"]
        self.assertTrue(result.iloc[:l_star].isna().all())
        self.assertTrue(result.iloc[l_star:].notna().all())


class InvertTests(unittest.TestCase):
    """DU-014: exact invert, convert, and the walk information set."""

    D = 0.95

    def setUp(self) -> None:
        index = months(80)
        rng = np.random.default_rng(SEED + 11)
        self.log_cpi = pd.Series(rng.normal(size=len(index)).cumsum() + 5.0, index=index, name="CPI")
        self.d = self.D
        self.weights = ffd_weights(self.d)
        self.z = ffd_series(self.log_cpi, self.d)

    def test_invert_round_trips_ffd_away_from_the_burn_in(self) -> None:
        burn_in = len(self.weights) - 1
        for position in range(burn_in + 8, burn_in + 24):
            month = self.log_cpi.index[position]
            lags = [float(self.log_cpi.iloc[position - lag]) for lag in range(1, len(self.weights))]
            recovered = invert_ffd_step(float(self.z.loc[month]), lags, self.weights)
            self.assertAlmostEqual(recovered, float(self.log_cpi.iloc[position]), places=10)

    def test_pi_h_matches_the_registered_formula(self) -> None:
        origin = self.log_cpi.index[40]
        for horizon in (1, 3, 6, 12):
            later = origin + horizon
            expected = (1200.0 / horizon) * (
                float(self.log_cpi.loc[later]) - float(self.log_cpi.loc[origin])
            )
            self.assertEqual(
                pi_h_from_log(float(self.log_cpi.loc[later]), float(self.log_cpi.loc[origin]), horizon),
                expected,
            )

    def test_post_origin_predictors_are_absent_and_cpi_is_extended(self) -> None:
        origin = self.log_cpi.index[40]
        extra = origin + 1
        panel = pd.DataFrame(
            {
                "CPI": self.log_cpi,
                "OIL": pd.Series(np.arange(len(self.log_cpi), dtype=float), index=self.log_cpi.index),
            }
        )
        leaked = panel.copy()
        leaked.loc[extra, "OIL"] = 999.0
        result = extend_walk_panel(
            leaked, cpi="CPI", origin=origin, extra_log_cpi={extra: 1.5}, d=self.d
        )
        self.assertTrue(bool(pd.isna(result.loc[extra, "OIL"])))
        self.assertTrue(result.loc[:origin, "OIL"].equals(panel.loc[:origin, "OIL"]))
        self.assertFalse(bool(pd.isna(result.loc[extra, "CPI"])))
        self.assertTrue(result.loc[:origin, "OIL"].equals(leaked.loc[:origin, "OIL"]))

    def test_a_known_one_step_map_recovers_l_t_plus_h(self) -> None:
        origin = self.log_cpi.index[50]
        horizon = 3
        known = self.log_cpi.loc[:origin]
        truth_z = ffd_series(self.log_cpi, self.d)

        def one_step(current: pd.Series) -> float:
            next_month = current.index[-1] + 1
            return float(truth_z.loc[next_month])

        level_hat, pi_hat = walk_arm2_h1(known, horizon=horizon, d=self.d, one_step=one_step)
        final = origin + horizon
        self.assertAlmostEqual(level_hat, float(self.log_cpi.loc[final]), places=8)
        self.assertAlmostEqual(
            pi_hat,
            pi_h_from_log(float(self.log_cpi.loc[final]), float(self.log_cpi.loc[origin]), horizon),
            places=8,
        )

    def test_a_future_predictor_cannot_change_the_walk_panel(self) -> None:
        origin = self.log_cpi.index[40]
        extra = origin + 1
        oil = pd.Series(np.arange(len(self.log_cpi), dtype=float), index=self.log_cpi.index)
        clean = pd.DataFrame({"CPI": self.log_cpi, "OIL": oil})
        dirty = clean.copy()
        dirty.loc[extra:, "OIL"] = oil.loc[extra:] + 100.0
        extra_log = {extra: float(self.log_cpi.loc[extra])}
        left = extend_walk_panel(clean, cpi="CPI", origin=origin, extra_log_cpi=extra_log, d=self.d)
        right = extend_walk_panel(dirty, cpi="CPI", origin=origin, extra_log_cpi=extra_log, d=self.d)
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        self.assertTrue(left.loc[extra:, "OIL"].isna().all())

    def test_invert_refuses_a_short_lag_window(self) -> None:
        with self.assertRaises(ValueError):
            invert_ffd_step(0.0, [1.0], self.weights)

    def test_pi_h_refuses_a_non_positive_horizon(self) -> None:
        with self.assertRaises(ValueError):
            pi_h_from_log(1.0, 0.0, 0)
