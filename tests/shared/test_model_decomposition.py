"""Task 4.2.5a: the CPI decomposition head, as Food and Energy spreads on Core.

Expectations are written from DU-006's definitions and from hand computation,
not from the module. The real-snapshot tests read
``data/derived-v5/master_events.csv`` through as-of selection of their own,
because the vintage rule is the caller's responsibility: the module under test
only ever sees an already-selected raw history.
"""
import json
import unittest
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from abacus_core.model import decomposition as decomp
from abacus_core.model.ar_skip import (
    ANNUALISATION, AR_HORIZONS, ArHead, ArSkipError, EXCLUSION_INCOMPLETE_HISTORY,
    ar_parameter_groups, build_ar_design, build_ar_features, fit_ar_head,
)
from abacus_core.model.decomposition import (
    COMPONENT_NODES, CORE_NODE, ENERGY_NODE, EXCLUSION_INCOMPLETE_COMPONENT_HISTORY, FOOD_NODE,
    DecompHead, DecompositionError, JointDesign,
    build_joint_design, build_spread_features, build_spread_matrix,
    fit_joint_heads, levels_required, linear_terms, matching_ar_term,
    parse_spread_feature_names, recombination_diagnostic, spread_feature_names, spread_window,
    SpreadOrigin,
)
from abacus_core.model.decoder import MLPDecoder, STGNN
from abacus_core.model.loss import TargetScale, fit_target_scale, supervised_loss
from abacus_core.model.rgat import RGATStack
from abacus_core.model.tcn import CausalTCN
from abacus_core.model.tensors import OBSERVED
from abacus_core.model.training import (
    LINEAR_HEAD_WEIGHT_DECAY, WEIGHT_DECAY, fit_fixed_epochs, make_optimizer, param_groups,
)
from abacus_core.timing import FoldWindow

ROOT = Path(__file__).resolve().parents[2]
MASTER_EVENTS = ROOT / "data/derived-v5/master_events.csv"
FROZEN_CONFIG = ROOT / "config/frozen_series_config_v1.json"
CPI = "CPIAUCNS"

#: The pre-registration's grid: 432 months from 1990-01 to 2025-12.
MONTH_ENDS = pd.date_range("1990-01-31", periods=432, freq="ME")
#: PR-3.9's test period, which Amendment 3 item 7 starts at 2010-01-31.
#: No origin here may depend on a proxied component vintage.
TEST_PERIOD_START = pd.Timestamp("2010-01-31")
#: Measured on this snapshot: Core and Energy carry no vintage before this date.
#: ALFRED's realtime_start is 1996-12-12 and the events file dates releases a day later.
COMPONENT_FIRST_VINTAGE = pd.Timestamp("1996-12-12")
COMPONENT_FIRST_RELEASE = pd.Timestamp("1996-12-13")
#: The last reference month Core and Energy reach only through the back-filled block.
#: 1996-11 arrived on its own release date, the same one CPIAUCNS carries.
PROXY_LAST_MONTH = pd.Period("1996-10", "M")
#: Reference month absent for all four series in this snapshot: the recorded
#: invariant-9 exception (null_value_row, expected 2025-10). It blocks the AR
#: head and the spread columns alike.
SNAPSHOT_GAP_MONTH = pd.Period("2025-10", "M")
#: The one grid origin whose window spans that gap at every horizon.
SNAPSHOT_GAP_ORIGIN = pd.Timestamp("2025-12-31")

WINDOWS = {1: 1, 3: 3, 6: 6, 12: 12}


def monthly(values, *, start="2000-01", name=CPI) -> pd.Series:
    months = pd.period_range(start, periods=len(values), freq="M")
    return pd.Series(np.asarray(values, dtype=float), index=months, name=name)


def geometric(rate, *, start="2000-01", periods=48, base=100.0, name=CPI) -> pd.Series:
    """A series whose monthly log change is exactly ``log(1 + rate)`` every month."""
    return monthly([base * (1.0 + rate) ** step for step in range(periods)], start=start, name=name)


def component_set(core_rate, food_rate, energy_rate, **kwargs) -> dict[str, pd.Series]:
    """Three histories with exact, distinct constant growth rates."""
    return {
        CORE_NODE: geometric(core_rate, name=CORE_NODE, **kwargs),
        FOOD_NODE: geometric(food_rate, name=FOOD_NODE, **kwargs),
        ENERGY_NODE: geometric(energy_rate, name=ENERGY_NODE, **kwargs),
    }


def annualised(rate, window) -> float:
    """``(1200 / W) * log((1 + rate) ** W)``, the registered unit at that window."""
    return (ANNUALISATION / window) * window * float(np.log1p(rate))


def noisy(seed, base, drift, noise, *, periods=96, start="1989-01", name=CPI) -> pd.Series:
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, periods=periods, freq="M")
    steps = drift + noise * rng.standard_normal(periods)
    return pd.Series(base * np.exp(np.cumsum(steps)), index=months, name=name, dtype=float)


def synthetic_fold(month_ends, horizon, *, train_months=60, fold_id=0) -> FoldWindow:
    """A hand-built fold with the pre-registration's geometry."""
    embargo = max(3, horizon - 1)
    train = tuple(range(train_months))
    purge = tuple(range(train_months, train_months + horizon))
    after = train_months + horizon + embargo
    return FoldWindow(
        train_positions=train,
        validation_positions=(),
        test_positions=tuple(range(after, after + 12)),
        purge_positions=purge,
        embargo_positions=tuple(range(train_months + horizon, after)),
        month_ends=tuple(pd.Timestamp(value) for value in month_ends),
        policy_identity=sha256(f"4.2.5a h={horizon} fold={fold_id}".encode()).hexdigest(),
        fold_id=fold_id,
    )


def joint_fixture(horizon, *, seed=0, periods=96, train_months=60):
    """A complete AR design, component histories and the joint design over both."""
    months = pd.period_range("1989-01", periods=periods, freq="M")
    ends = pd.date_range("1989-01-31", periods=periods, freq="ME")
    cpi = noisy(seed, 127.0, 0.0025, 0.0020, periods=periods)
    components = {
        CORE_NODE: noisy(seed + 1, 130.0, 0.0024, 0.0015, periods=periods, name=CORE_NODE),
        FOOD_NODE: noisy(seed + 2, 131.0, 0.0030, 0.0030, periods=periods, name=FOOD_NODE),
        ENERGY_NODE: noisy(seed + 3, 97.0, 0.0015, 0.0090, periods=periods, name=ENERGY_NODE),
    }
    fold = synthetic_fold(ends, horizon, train_months=train_months)
    labels = np.random.default_rng(seed + 9).standard_normal(periods)
    ar_design = build_ar_design(
        {position: cpi.loc[:months[position]] for position in fold.train_positions},
        fold=fold,
        horizon=horizon,
        labels=labels,
        label_known_at=[pd.Timestamp("1989-01-01")] * periods,
        lag_months=1,
    )
    histories = {
        position: {name: series.loc[:months[position]] for name, series in components.items()}
        for position in fold.train_positions
    }
    return cpi, components, ar_design, build_joint_design(ar_design, histories, lag_months=1)


def wired_fold(horizon=6, *, seed=0, periods=96, train_months=60, **design_options):
    """Raw parts of one fold, with position 13 the first origin holding thirteen levels."""
    months = pd.period_range("1989-01", periods=periods, freq="M")
    ends = pd.date_range("1989-01-31", periods=periods, freq="ME")
    fold = synthetic_fold(ends, horizon, train_months=train_months)
    cpi = noisy(seed, 127.0, 0.0025, 0.0020, periods=periods)
    components = {
        CORE_NODE: noisy(seed + 1, 130.0, 0.0024, 0.0015, periods=periods, name=CORE_NODE),
        FOOD_NODE: noisy(seed + 2, 131.0, 0.0030, 0.0030, periods=periods, name=FOOD_NODE),
        ENERGY_NODE: noisy(seed + 3, 97.0, 0.0015, 0.0090, periods=periods, name=ENERGY_NODE),
    }
    every = range(periods)
    return SimpleNamespace(
        horizon=horizon,
        months=months,
        fold=fold,
        cpi=cpi,
        components=components,
        labels=2.5 + np.random.default_rng(seed + 9).standard_normal(periods),
        cpi_histories={p: cpi.loc[:months[p]] for p in every},
        component_histories={p: {n: s.loc[:months[p]] for n, s in components.items()} for p in every},
        design_options=design_options,
    )


def wired_design(parts, lag_months=1):
    """The joint design over a fold's parts, built only from what the design builders read."""
    ar_design = build_ar_design(
        parts.cpi_histories,
        fold=parts.fold,
        horizon=parts.horizon,
        labels=parts.labels,
        label_known_at=[pd.Timestamp("1989-01-01")] * len(parts.labels),
        lag_months=lag_months,
        **parts.design_options,
    )
    return build_joint_design(ar_design, parts.component_histories, lag_months=lag_months)


def wired_fit(parts):
    """``fit_fold_heads`` on the parts, with every finite label admitted by the mask."""
    targets = torch.from_numpy(parts.labels)
    return decomp.fit_fold_heads(wired_design(parts), targets, torch.isfinite(targets))


def fit_bytes(fit):
    """Every number a fold's fit produces, for bit-identity checks."""
    ar_head, decomp_head, report, scale = fit
    tensors = (ar_head.weight, ar_head.bias, decomp_head.weight, scale.mean, scale.scale)
    return tuple(t.detach().numpy().tobytes() for t in tensors), report.positions


def window_change(series, anchor, window) -> float:
    """The registered W-month annualised log change at one anchor, by hand."""
    logs = np.log(series.to_numpy(dtype=float))
    position = {month: index for index, month in enumerate(series.index)}
    return float((ANNUALISATION / window) * (logs[position[anchor]] - logs[position[anchor - window]]))


@lru_cache(maxsize=1)
def component_level_events() -> pd.DataFrame:
    """Finite level events for CPIAUCNS and the three components, all vintages."""
    if not MASTER_EVENTS.is_file():
        raise AssertionError(f"the published snapshot is missing: {MASTER_EVENTS}")
    frame = pd.read_csv(MASTER_EVENTS, usecols=["series", "period_end", "known_at", "value", "state"])
    frame = frame.loc[
        frame["series"].isin([CPI, *COMPONENT_NODES])
        & frame["state"].eq("finite")
        & frame["value"].notna(),
        ["series", "period_end", "known_at", "value"],
    ].copy()
    for column in ("period_end", "known_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
    return frame.sort_values(["series", "period_end", "known_at"]).reset_index(drop=True)


def first_release_by_month(series_id) -> pd.Series:
    """The earliest ``known_at`` per reference month for one series."""
    frame = component_level_events()
    rows = frame.loc[frame["series"].eq(series_id)]
    months = pd.PeriodIndex(pd.DatetimeIndex(rows["period_end"]), freq="M")
    return pd.Series(rows["known_at"].to_numpy(), index=months).groupby(level=0).min()


class ColumnTests(unittest.TestCase):
    def test_names_order_and_window_per_horizon(self):
        for horizon, window in WINDOWS.items():
            self.assertEqual(spread_window(horizon), window)
            self.assertEqual(
                spread_feature_names(horizon),
                (f"spread_energy_w{window}", f"spread_food_w{window}"),
            )
            self.assertEqual(levels_required(horizon), window + 1)

    def test_h12_uses_a_twelve_month_window(self):                 # A-4: the cumulative h-month term
        self.assertEqual(spread_window(12), 12)
        self.assertEqual(matching_ar_term(12), "c12")
        self.assertNotEqual(spread_feature_names(12), spread_feature_names(6))

    def test_window_matches_a_column_the_ar_head_carries(self):
        for horizon in AR_HORIZONS:
            term = matching_ar_term(horizon)
            self.assertIn(term, ArHead(horizon).names)
            expected = int(term[1:]) if term.startswith("c") else 1
            self.assertEqual(spread_window(horizon), expected)

    def test_the_longest_row_needs_the_ar_head_s_thirteen_levels(self):
        self.assertEqual(max(levels_required(horizon) for horizon in AR_HORIZONS), 13)
        self.assertEqual(levels_required(12), 13)

    def test_rejects_an_unregistered_horizon(self):
        with self.assertRaises(DecompositionError) as caught:
            spread_window(2)
        self.assertIn("is not one of", str(caught.exception))

    def test_parse_rejects_the_wrong_order(self):
        with self.assertRaises(DecompositionError) as caught:
            parse_spread_feature_names(("spread_food_w6", "spread_energy_w6"), 6)
        self.assertIn("energy then food", str(caught.exception))

    def test_parse_rejects_the_wrong_window(self):
        with self.assertRaises(DecompositionError) as caught:
            parse_spread_feature_names(("spread_energy_w3", "spread_food_w3"), 6)
        self.assertIn("uses window 6", str(caught.exception))

    def test_parse_rejects_a_foreign_name(self):
        with self.assertRaises(DecompositionError) as caught:
            parse_spread_feature_names(("c6", "spread_food_w6"), 6)
        self.assertIn("not spread column names", str(caught.exception))


class UnitTests(unittest.TestCase):
    def test_values_are_the_hand_computed_spreads(self):
        histories = component_set(0.004, 0.006, 0.001, periods=48)
        for horizon, window in WINDOWS.items():
            vector = build_spread_features(
                histories, origin=pd.Timestamp("2003-06-30"), horizon=horizon, lag_months=1
            )
            expected = (
                annualised(0.001, window) - annualised(0.004, window),
                annualised(0.006, window) - annualised(0.004, window),
            )
            np.testing.assert_allclose(vector.values, expected, rtol=0, atol=1e-9)
            self.assertEqual(vector.window, window)
            self.assertEqual(len(vector.months), window + 1)

    def test_a_spread_is_zero_when_the_components_move_together(self):
        histories = component_set(0.003, 0.003, 0.003, periods=48)
        vector = build_spread_features(
            histories, origin=pd.Timestamp("2003-06-30"), horizon=6, lag_months=1
        )
        np.testing.assert_allclose(vector.values, (0.0, 0.0), rtol=0, atol=1e-12)

    def test_the_spread_column_is_in_the_matching_ar_term_s_units(self):
        """Energy alone, against a flat Core, equals what the AR head would report for Energy."""
        for horizon, window in WINDOWS.items():
            rate = 0.004
            histories = component_set(0.0, 0.0, rate, periods=48)
            vector = build_spread_features(
                histories, origin=pd.Timestamp("2003-06-30"), horizon=horizon, lag_months=1
            )
            ar_row = build_ar_features(
                geometric(rate, periods=48), origin=pd.Timestamp("2003-06-30"),
                horizon=horizon, lag_months=1,
            )
            term = list(ar_row.names).index(matching_ar_term(horizon))
            self.assertAlmostEqual(float(vector.values[0]), float(ar_row.values[term]), places=9)
            self.assertAlmostEqual(float(vector.values[1]), -annualised(0.0, window), places=12)


class AnchorTests(unittest.TestCase):
    def test_anchor_is_the_latest_month_inside_the_lag_cutoff(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        vector = build_spread_features(
            histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=1
        )
        self.assertEqual(vector.cutoff, pd.Period("2002-04", "M"))
        self.assertEqual(vector.anchor, pd.Period("2002-04", "M"))
        self.assertEqual(vector.months[0], pd.Period("2001-10", "M"))

    def test_a_longer_lag_moves_the_anchor_back(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        anchors = [
            build_spread_features(
                histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=lag
            ).anchor
            for lag in (1, 2, 3)
        ]
        self.assertEqual(anchors, [pd.Period(m, "M") for m in ("2002-04", "2002-03", "2002-02")])

    def test_a_late_release_in_one_component_moves_the_common_anchor_back(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        histories[ENERGY_NODE] = histories[ENERGY_NODE].drop(pd.Period("2002-04", "M"))
        vector = build_spread_features(
            histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=1
        )
        self.assertEqual(vector.anchor, pd.Period("2002-03", "M"))
        self.assertNotIn(pd.Period("2002-04", "M"), vector.months)

    def test_a_late_release_is_not_healed_by_reading_past_the_cutoff(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        histories[ENERGY_NODE] = histories[ENERGY_NODE].drop(pd.Period("2002-04", "M"))
        before = build_spread_features(
            histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=1
        )
        self.assertLess(before.anchor.to_timestamp(), pd.Timestamp("2002-04-30"))

    def test_a_gap_inside_the_window_raises_rather_than_moving_the_anchor(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        histories[FOOD_NODE] = histories[FOOD_NODE].copy()
        histories[FOOD_NODE].loc[pd.Period("2002-01", "M")] = np.nan
        with self.assertRaises(DecompositionError) as caught:
            build_spread_features(
                histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=1
            )
        self.assertIn("2002-01", str(caught.exception))
        self.assertIn(FOOD_NODE, str(caught.exception))

    def test_too_little_history_raises(self):
        histories = component_set(0.002, 0.003, 0.004, start="2000-01", periods=4)
        with self.assertRaises(DecompositionError) as caught:
            build_spread_features(
                histories, origin=pd.Timestamp("2000-05-31"), horizon=6, lag_months=1
            )
        self.assertIn("is missing", str(caught.exception))

    def test_no_admissible_month_raises(self):
        histories = component_set(0.002, 0.003, 0.004, start="2000-01", periods=12)
        with self.assertRaises(DecompositionError) as caught:
            build_spread_features(
                histories, origin=pd.Timestamp("1999-06-30"), horizon=6, lag_months=1
            )
        self.assertIn("no reference month at or before", str(caught.exception))

    def test_a_missing_component_raises_rather_than_dropping_a_column(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        del histories[ENERGY_NODE]
        with self.assertRaises(DecompositionError) as caught:
            build_spread_features(
                histories, origin=pd.Timestamp("2003-06-30"), horizon=6, lag_months=1
            )
        self.assertIn(ENERGY_NODE, str(caught.exception))

    def test_a_nonpositive_level_raises(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        histories[CORE_NODE] = histories[CORE_NODE].copy()
        histories[CORE_NODE].loc[pd.Period("2002-02", "M")] = 0.0
        with self.assertRaises(DecompositionError) as caught:
            build_spread_features(
                histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=1
            )
        self.assertIn("finite and positive", str(caught.exception))

    def test_a_timezone_aware_origin_keeps_its_local_month(self):
        histories = component_set(0.002, 0.003, 0.004, periods=48)
        aware = build_spread_features(
            histories, origin=pd.Timestamp("2002-05-31", tz="America/New_York"),
            horizon=6, lag_months=1,
        )
        naive = build_spread_features(
            histories, origin=pd.Timestamp("2002-05-31"), horizon=6, lag_months=1
        )
        self.assertEqual(aware.anchor, naive.anchor)
        np.testing.assert_array_equal(aware.values, naive.values)


class NoFutureDependenceTests(unittest.TestCase):
    def test_perturbing_any_month_after_the_anchor_leaves_the_row_identical(self):
        origin = pd.Timestamp("2003-06-30")
        for horizon in AR_HORIZONS:
            base = component_set(0.004, 0.006, 0.001, periods=48)
            reference = build_spread_features(
                base, origin=origin, horizon=horizon, lag_months=1
            )
            for series in COMPONENT_NODES:
                perturbed = {name: value.copy() for name, value in base.items()}
                later = [m for m in perturbed[series].index if m > reference.anchor]
                self.assertTrue(later, "the fixture must carry months after the anchor")
                perturbed[series].loc[later] *= 1.5
                after = build_spread_features(
                    perturbed, origin=origin, horizon=horizon, lag_months=1
                )
                self.assertEqual(after.anchor, reference.anchor)
                np.testing.assert_array_equal(after.values, reference.values)

    def test_perturbing_a_month_inside_the_window_does_change_the_row(self):
        origin = pd.Timestamp("2003-06-30")
        base = component_set(0.004, 0.006, 0.001, periods=48)
        reference = build_spread_features(base, origin=origin, horizon=6, lag_months=1)
        perturbed = {name: value.copy() for name, value in base.items()}
        perturbed[ENERGY_NODE].loc[reference.anchor] *= 1.1
        after = build_spread_features(perturbed, origin=origin, horizon=6, lag_months=1)
        self.assertFalse(np.array_equal(after.values, reference.values))

    def test_a_month_beyond_the_cutoff_is_never_read(self):
        origin = pd.Timestamp("2003-06-30")
        base = component_set(0.004, 0.006, 0.001, periods=48)
        trimmed = {
            name: value.loc[: pd.Period("2003-05", "M")] for name, value in base.items()
        }
        self.assertEqual(
            build_spread_features(base, origin=origin, horizon=6, lag_months=1).values.tolist(),
            build_spread_features(trimmed, origin=origin, horizon=6, lag_months=1).values.tolist(),
        )


class ForecastMatrixTests(unittest.TestCase):
    def test_matrix_keeps_the_requested_order(self):
        histories = component_set(0.004, 0.006, 0.001, periods=48)
        origins = [
            SpreadOrigin(position, pd.Timestamp(end), histories)
            for position, end in enumerate(pd.date_range("2003-01-31", periods=4, freq="ME"))
        ]
        matrix = build_spread_matrix(origins, horizon=6, lag_months=1)
        self.assertEqual(matrix.positions, (0, 1, 2, 3))
        self.assertEqual(matrix.values.shape, (4, 2))
        self.assertEqual(matrix.names, spread_feature_names(6))

    def test_an_incomplete_test_origin_raises_instead_of_being_dropped(self):
        short = component_set(0.004, 0.006, 0.001, start="2003-01", periods=3)
        origins = [SpreadOrigin(0, pd.Timestamp("2003-03-31"), short)]
        with self.assertRaises(DecompositionError):
            build_spread_matrix(origins, horizon=6, lag_months=1)


class JointDesignTests(unittest.TestCase):
    def test_rows_are_the_intersection_and_the_loss_is_reported(self):
        _, components, ar_design, design = joint_fixture(6)
        self.assertEqual(design.ar_rows, len(ar_design.rows))
        self.assertEqual(len(design.rows), design.ar_rows - design.ar_rows_dropped)
        self.assertEqual(design.positions, ar_design.positions)
        self.assertEqual(design.ar_rows_dropped, 0)

    def test_a_short_component_history_costs_ar_rows_with_its_own_reason(self):
        months = pd.period_range("1989-01", periods=96, freq="M")
        _, components, ar_design, _ = joint_fixture(6)
        histories = {}
        for row in ar_design.rows:
            position = row.position
            cut = {
                name: series.loc[pd.Period("1990-01", "M"): months[position]]
                for name, series in components.items()
            }
            histories[position] = cut
        design = build_joint_design(ar_design, histories, lag_months=1)
        self.assertGreater(design.ar_rows_dropped, 0)
        self.assertEqual(
            set(design.exclusion_reasons()),
            {decomp.EXCLUSION_INCOMPLETE_COMPONENT_HISTORY},
        )
        self.assertIn("incomplete_component_history", design.summary())

    def test_a_missing_position_is_logged_not_dropped_silently(self):
        _, components, ar_design, design = joint_fixture(6)
        months = pd.period_range("1989-01", periods=96, freq="M")
        histories = {
            row.position: {n: s.loc[:months[row.position]] for n, s in components.items()}
            for row in ar_design.rows[1:]
        }
        trimmed = build_joint_design(ar_design, histories, lag_months=1)
        self.assertEqual(len(trimmed.rows), len(design.rows) - 1)
        self.assertEqual(
            trimmed.exclusion_reasons(), {decomp.EXCLUSION_NO_COMPONENT_HISTORY: 1}
        )

    def test_an_anchor_that_differs_from_the_ar_anchor_is_excluded(self):
        _, components, ar_design, _ = joint_fixture(6)
        months = pd.period_range("1989-01", periods=96, freq="M")
        histories = {}
        for index, row in enumerate(ar_design.rows):
            cut = {n: s.loc[:months[row.position]].copy() for n, s in components.items()}
            if index == 0:
                cut[ENERGY_NODE] = cut[ENERGY_NODE].drop(row.anchor)
            histories[row.position] = cut
        design = build_joint_design(ar_design, histories, lag_months=1)
        self.assertEqual(
            design.exclusion_reasons(), {decomp.EXCLUSION_ANCHOR_MISMATCH: 1}
        )
        self.assertIn("AR anchor", design.exclusions[0].detail)

    def test_every_row_carries_the_ar_row_s_label_and_anchor(self):
        _, _, ar_design, design = joint_fixture(3)
        by_position = {row.position: row for row in ar_design.rows}
        for row in design.rows:
            self.assertEqual(row.label, by_position[row.position].label)
            self.assertEqual(row.anchor, by_position[row.position].anchor)
            np.testing.assert_array_equal(row.ar_features, by_position[row.position].features)

    def test_matrix_is_ar_columns_then_spread_columns(self):
        _, _, _, design = joint_fixture(6)
        self.assertEqual(design.names, (*design.ar_names, *design.spread_names))
        np.testing.assert_array_equal(
            design.matrix, np.column_stack([design.ar_matrix, design.spread_matrix])
        )


class JointFitTests(unittest.TestCase):
    def test_equals_a_hand_built_lstsq_on_the_concatenated_design(self):
        """target_mean=0.0 fits the raw labels, as ar_skip.fit_ar_head does."""
        for horizon in AR_HORIZONS:
            _, _, _, design = joint_fixture(horizon)
            _, _, report = fit_joint_heads(design, target_mean=0.0)
            augmented = np.column_stack([np.ones(len(design.rows)), design.matrix])
            expected, _, rank, _ = np.linalg.lstsq(augmented, design.labels, rcond=None)
            np.testing.assert_allclose(
                np.concatenate([[report.intercept], report.coefficients]), expected,
                rtol=0, atol=1e-12,
            )
            self.assertEqual(report.rank, int(rank))
            self.assertEqual(report.n_parameters, design.matrix.shape[1] + 1)

    def test_a_non_default_ar_design_keeps_its_own_columns(self):
        """ar_skip's optional lag and SD settings must survive the joint fit."""
        months = pd.period_range("1989-01", periods=96, freq="M")
        ends = pd.date_range("1989-01-31", periods=96, freq="ME")
        cpi = noisy(21, 127.0, 0.0025, 0.0020)
        components = {
            CORE_NODE: noisy(22, 130.0, 0.0024, 0.0015, name=CORE_NODE),
            FOOD_NODE: noisy(23, 131.0, 0.0030, 0.0030, name=FOOD_NODE),
            ENERGY_NODE: noisy(24, 97.0, 0.0015, 0.0090, name=ENERGY_NODE),
        }
        fold = synthetic_fold(ends, 6)
        ar_design = build_ar_design(
            {p: cpi.loc[:months[p]] for p in fold.train_positions},
            fold=fold, horizon=6,
            labels=np.random.default_rng(25).standard_normal(96),
            label_known_at=[pd.Timestamp("1989-01-01")] * 96,
            lag_months=1, n_short_lags=5, sd_window=6,
        )
        self.assertIn("d4", ar_design.names)
        self.assertIn("sd6", ar_design.names)
        design = build_joint_design(
            ar_design,
            {p: {n: s.loc[:months[p]] for n, s in components.items()}
             for p in fold.train_positions},
            lag_months=1,
        )
        ar_head, decomp_head, report = fit_joint_heads(design, target_mean=0.0)
        self.assertEqual(tuple(ar_head.names), tuple(ar_design.names))
        self.assertEqual(ar_head.n_short_lags, 5)
        self.assertEqual(ar_head.sd_window, 6)
        self.assertEqual(len(report.ar_coefficients), len(ar_design.names))
        self.assertEqual(decomp_head.names, spread_feature_names(6))

    def test_the_heads_carry_the_split_solution(self):
        _, _, _, design = joint_fixture(6)
        ar_head, decomp_head, report = fit_joint_heads(design, target_mean=0.0)
        np.testing.assert_allclose(
            ar_head.weight.detach().numpy().ravel(),
            np.array(report.ar_coefficients, dtype=np.float32), rtol=1e-6, atol=1e-6,
        )
        np.testing.assert_allclose(
            decomp_head.weight.detach().numpy().ravel(),
            np.array(report.spread_coefficients, dtype=np.float32), rtol=1e-6, atol=1e-6,
        )
        self.assertAlmostEqual(float(ar_head.bias.item()), report.intercept, places=5)
        self.assertEqual(len(report.spread_coefficients), 2)

    def test_the_two_heads_sum_to_the_joint_fit(self):
        _, _, _, design = joint_fixture(6)
        ar_head, decomp_head, report = fit_joint_heads(design, target_mean=0.0)
        augmented = np.column_stack([np.ones(len(design.rows)), design.matrix])
        fitted = augmented @ np.concatenate([[report.intercept], report.coefficients])
        predicted = linear_terms(
            ar_head, decomp_head,
            torch.from_numpy(design.ar_matrix).float(),
            torch.from_numpy(design.spread_matrix).float(),
        )
        np.testing.assert_allclose(
            predicted.detach().numpy(), fitted.astype(np.float32), rtol=3e-4, atol=3e-4
        )

    def test_the_joint_fit_differs_from_the_ar_only_fit(self):
        """If it did not, the spread columns would be doing nothing."""
        _, _, ar_design, design = joint_fixture(6)
        _, _, joint = fit_joint_heads(design, target_mean=0.0)
        _, ar_only = fit_ar_head(ar_design)
        self.assertFalse(
            np.allclose(joint.ar_coefficients, ar_only.coefficients, rtol=1e-6, atol=1e-6)
        )

    def test_rank_deficiency_is_reported_and_not_regularised(self):
        _, _, _, design = joint_fixture(6)
        rows = tuple(
            type(row)(
                position=row.position, origin=row.origin, anchor=row.anchor,
                ar_features=row.ar_features,
                spread_features=np.array([row.spread_features[0], row.spread_features[0]]),
                label=row.label,
            )
            for row in design.rows
        )
        duplicated = JointDesign(
            horizon=design.horizon, window=design.window, ar_names=design.ar_names,
            spread_names=design.spread_names, rows=rows, exclusions=design.exclusions,
            ar_rows=design.ar_rows, lag_months=design.lag_months,
        )
        _, _, report = fit_joint_heads(duplicated, target_mean=0.0)
        self.assertTrue(report.rank_deficient)
        self.assertLess(report.rank, report.n_parameters)
        self.assertIn("rank deficient", report.summary())

    def test_no_usable_row_raises(self):
        _, _, _, design = joint_fixture(6)
        empty = JointDesign(
            horizon=design.horizon, window=design.window, ar_names=design.ar_names,
            spread_names=design.spread_names, rows=(), exclusions=design.exclusions,
            ar_rows=design.ar_rows, lag_months=design.lag_months,
        )
        with self.assertRaises(DecompositionError) as caught:
            fit_joint_heads(empty, target_mean=0.0)
        self.assertIn("no usable training row", str(caught.exception))

    def test_a_design_whose_matrix_is_narrower_than_its_names_raises(self):
        """A hand-built design cannot broadcast one coefficient across the declared columns.

        build_joint_design cannot produce this; the guard is for a design assembled
        by hand, the decomposition-side counterpart of the ar_skip gap Jamal reported.
        """
        _, _, _, design = joint_fixture(6)
        narrowed = type(design)(
            horizon=design.horizon,
            window=design.window,
            ar_names=design.ar_names,
            spread_names=design.spread_names,
            rows=tuple(
                type(row)(
                    position=row.position, origin=row.origin, anchor=row.anchor,
                    ar_features=row.ar_features[:1], spread_features=row.spread_features,
                    label=row.label,
                )
                for row in design.rows
            ),
            exclusions=design.exclusions,
            ar_rows=design.ar_rows, lag_months=design.lag_months,
        )
        with self.assertRaises(DecompositionError) as caught:
            fit_joint_heads(narrowed, target_mean=0.0)
        self.assertIn("but the design holds", str(caught.exception))

    def test_a_target_mean_moves_the_intercept_and_leaves_every_slope(self):
        """Centring the labels shifts the coefficient on the constant column alone.

        That is what lets one call serve both conventions: 0.0 for ar_skip's raw
        labels, the fold's TargetScale mean for D-061's centred fit.
        """
        _, _, _, design = joint_fixture(6)
        _, _, raw = fit_joint_heads(design, target_mean=0.0)
        mean = float(design.labels.mean())
        self.assertGreater(abs(mean), 1e-3)
        _, _, centred = fit_joint_heads(design, target_mean=mean)
        np.testing.assert_allclose(
            centred.coefficients, raw.coefficients, rtol=0, atol=1e-10
        )
        self.assertAlmostEqual(centred.intercept, raw.intercept - mean, places=9)

    def test_target_mean_has_no_default(self):
        """Omitting it is a TypeError, not a silent raw-label fit (D-061)."""
        _, _, _, design = joint_fixture(6)
        with self.assertRaises(TypeError) as caught:
            fit_joint_heads(design)                                    # type: ignore[call-arg]
        self.assertIn("target_mean", str(caught.exception))

    def test_a_nonfinite_target_mean_raises(self):
        _, _, _, design = joint_fixture(6)
        with self.assertRaises(DecompositionError) as caught:
            fit_joint_heads(design, target_mean=float("nan"))
        self.assertIn("target_mean must be finite", str(caught.exception))

    def test_the_report_names_what_the_spread_half_cost(self):
        _, components, ar_design, _ = joint_fixture(6)
        months = pd.period_range("1989-01", periods=96, freq="M")
        histories = {
            row.position: {n: s.loc[:months[row.position]] for n, s in components.items()}
            for row in ar_design.rows[2:]
        }
        design = build_joint_design(ar_design, histories, lag_months=1)
        _, _, report = fit_joint_heads(design, target_mean=0.0)
        self.assertEqual(report.ar_rows_dropped, 2)
        self.assertEqual(dict(report.exclusion_counts), {decomp.EXCLUSION_NO_COMPONENT_HISTORY: 2})
        self.assertIn("ar_rows_lost=2", report.summary())


class HeadTests(unittest.TestCase):
    def test_the_head_has_no_bias(self):
        head = DecompHead(6)
        self.assertIsNone(head.linear.bias)
        self.assertEqual([name for name, _ in head.named_parameters()], ["linear.weight"])

    def test_an_unfit_head_contributes_exactly_zero(self):
        head = DecompHead(6)
        output = head(torch.randn(5, 2))
        torch.testing.assert_close(output, torch.zeros(5), rtol=0, atol=0)

    def test_forward_shape_and_width(self):
        head = DecompHead(3)
        self.assertEqual(head(torch.randn(7, 2)).shape, (7,))
        with self.assertRaises(DecompositionError) as caught:
            head(torch.randn(7, 3))
        self.assertIn("takes 2 columns", str(caught.exception))

    def test_forward_rejects_a_non_tensor_and_the_wrong_rank(self):
        head = DecompHead(3)
        with self.assertRaises(DecompositionError) as caught:
            head(np.zeros((7, 2)))
        self.assertIn("must be a torch tensor", str(caught.exception))
        with self.assertRaises(DecompositionError) as caught:
            head(torch.randn(7, 2, 1))
        self.assertIn("[batch, columns]", str(caught.exception))

    def test_forward_rejects_an_integer_tensor(self):
        with self.assertRaises(DecompositionError) as caught:
            DecompHead(3)(torch.zeros(4, 2, dtype=torch.int64))
        self.assertIn("floating point", str(caught.exception))

    def test_both_heads_land_in_the_linear_head_groups(self):
        _, _, _, design = joint_fixture(6)
        ar_head, decomp_head, _ = fit_joint_heads(design, target_mean=0.0)
        model = torch.nn.Linear(4, 4)
        groups = param_groups(model, linear_heads=[ar_head, decomp_head])
        self.assertEqual(len(groups), 4)
        head_weights, head_biases = groups[2], groups[3]
        identities = {id(p) for group in groups[2:] for p in group["params"]}
        self.assertEqual(
            identities,
            {id(ar_head.weight), id(ar_head.bias), id(decomp_head.weight)},
        )
        self.assertIn(id(decomp_head.weight), {id(p) for p in head_weights["params"]})
        self.assertEqual(head_weights["weight_decay"], 1e-2)
        self.assertEqual(head_biases["weight_decay"], 0.0)
        self.assertLess(head_weights["lr"], groups[0]["lr"])

    def test_the_spread_weights_decay_because_the_head_has_no_bias_name(self):
        """A bias-named parameter would land in the zero-decay group by mistake."""
        groups = param_groups(torch.nn.Linear(4, 4), linear_heads=[DecompHead(6)])
        self.assertEqual(len(groups[2]["params"]), 1)
        self.assertEqual(groups[3]["params"], [])

    def test_the_copied_parameters_stay_trainable(self):
        _, _, _, design = joint_fixture(6)
        ar_head, decomp_head, _ = fit_joint_heads(design, target_mean=0.0)
        for parameter in (ar_head.weight, ar_head.bias, decomp_head.weight):
            self.assertTrue(parameter.requires_grad)

    def test_a_backward_pass_reaches_both_heads(self):
        _, _, _, design = joint_fixture(6)
        ar_head, decomp_head, _ = fit_joint_heads(design, target_mean=0.0)
        output = linear_terms(
            ar_head, decomp_head,
            torch.from_numpy(design.ar_matrix).float(),
            torch.from_numpy(design.spread_matrix).float(),
        )
        output.sum().backward()
        self.assertIsNotNone(decomp_head.weight.grad)
        self.assertGreater(float(decomp_head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(ar_head.weight.grad.abs().sum()), 0.0)


class STGNNSeamTests(unittest.TestCase):
    """The D-061 contract (the linear-head seam), with the real two heads.

    STGNN adds ``target_mean`` back to every prediction (decoder.py:99), so the
    joint fit is given the same mean and the two cancel: step 0 reproduces the
    uncentred joint OLS fit. The test runs at a zero mean and at the fixture's
    own label mean, pinning that as mean-free.
    """

    HIDDEN, NODES, STEPS, BATCH, FEATURES = 4, 5, 8, 3, 6

    def model(self, mean):
        torch.manual_seed(0)
        scale = TargetScale(torch.tensor([mean]), torch.ones(1))
        return STGNN(
            CausalTCN(self.FEATURES, horizon=1, hidden=self.HIDDEN),
            RGATStack(self.HIDDEN),
            MLPDecoder(self.HIDDEN),
            (0,),
            scale,
        )

    def inputs(self, batch):
        torch.manual_seed(1)
        x = torch.randn(batch, self.STEPS, self.NODES, self.FEATURES)
        x[..., OBSERVED] = 1.0
        return x

    def seam(self, design, mean):
        """STGNN's target-0 prediction at step 0, with both heads in linear_terms."""
        ar_head, decomp_head, _ = fit_joint_heads(design, target_mean=mean)
        terms = linear_terms(
            ar_head, decomp_head,
            torch.from_numpy(design.ar_matrix).float(),
            torch.from_numpy(design.spread_matrix).float(),
        )
        edge_index = torch.tensor([[1], [0]], dtype=torch.int64)
        edge_type = torch.zeros(1, dtype=torch.int64)
        output = self.model(mean)(
            self.inputs(len(design.rows)), edge_index, edge_type, linear_terms=terms
        )
        return output.pred[:, 0]

    def test_step_zero_reproduces_the_joint_ols_fit(self):
        _, _, _, design = joint_fixture(6, train_months=20)
        augmented = np.column_stack([np.ones(len(design.rows)), design.matrix])
        solution, _, _, _ = np.linalg.lstsq(augmented, design.labels, rcond=None)
        expected = torch.from_numpy(augmented @ solution).float()
        mean = float(design.labels.mean())
        self.assertGreater(abs(mean), 1e-3)
        for value in (0.0, mean):
            with self.subTest(target_mean=value):
                torch.testing.assert_close(
                    self.seam(design, value), expected, rtol=2e-3, atol=2e-3
                )

    def test_a_raw_label_fit_against_a_nonzero_decoder_mean_is_wrong(self):
        """The hazard target_mean exists to prevent, pinned as a failure.

        Fitting at 0.0 while the decoder carries a nonzero TargetScale mean
        counts the level twice. The step-0 prediction is then the joint OLS fit
        shifted by that mean, which is why ``target_mean`` has no default.
        """
        _, _, _, design = joint_fixture(6, train_months=20)
        augmented = np.column_stack([np.ones(len(design.rows)), design.matrix])
        solution, _, _, _ = np.linalg.lstsq(augmented, design.labels, rcond=None)
        correct = torch.from_numpy(augmented @ solution).float()
        mean = float(design.labels.mean())
        self.assertGreater(abs(mean), 1e-3)

        # the decoder's mean is `mean`, but the heads were fitted on raw labels
        ar_head, decomp_head, _ = fit_joint_heads(design, target_mean=0.0)
        terms = linear_terms(
            ar_head, decomp_head,
            torch.from_numpy(design.ar_matrix).float(),
            torch.from_numpy(design.spread_matrix).float(),
        )
        edge_index = torch.tensor([[1], [0]], dtype=torch.int64)
        edge_type = torch.zeros(1, dtype=torch.int64)
        mismatched = self.model(mean)(
            self.inputs(len(design.rows)), edge_index, edge_type, linear_terms=terms
        ).pred[:, 0]

        # it is wrong, and wrong by exactly the mean the decoder added back
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(mismatched, correct, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(mismatched - mean, correct, rtol=2e-3, atol=2e-3)

    def test_without_the_decomposition_head_the_seam_is_wrong(self):
        """Dropping the spread term must move the step-0 prediction."""
        _, _, _, design = joint_fixture(6, train_months=20)
        ar_head, decomp_head, _ = fit_joint_heads(design, target_mean=0.0)
        ar_only = ar_head(torch.from_numpy(design.ar_matrix).float())
        both = linear_terms(
            ar_head, decomp_head,
            torch.from_numpy(design.ar_matrix).float(),
            torch.from_numpy(design.spread_matrix).float(),
        )
        self.assertFalse(torch.allclose(ar_only, both, rtol=1e-4, atol=1e-4))


class FitFoldHeadsTests(unittest.TestCase):
    """Fit membership (D-061, D-060): the scale and both heads see one row set."""

    def test_the_fixture_has_early_exclusions(self):
        parts = wired_fold()
        design = wired_design(parts)
        self.assertEqual(design.positions, tuple(range(13, 60)))

    def test_the_scale_is_fitted_on_the_joint_rows(self):
        parts = wired_fold()
        design = wired_design(parts)
        targets = torch.from_numpy(parts.labels)
        mask = torch.isfinite(targets)
        _, _, _, scale = decomp.fit_fold_heads(design, targets, mask)
        expected = fit_target_scale(targets, list(design.positions), mask)
        eligible = fit_target_scale(targets, list(parts.fold.train_positions), mask)
        self.assertTrue(torch.equal(scale.mean, expected.mean))
        self.assertTrue(torch.equal(scale.scale, expected.scale))
        self.assertFalse(torch.equal(scale.mean, eligible.mean))
        self.assertFalse(torch.equal(scale.scale, eligible.scale))

    def test_the_mask_reaches_the_scale_of_an_auxiliary_target(self):
        parts = wired_fold()
        design = wired_design(parts)
        table = torch.from_numpy(np.column_stack([parts.labels, parts.labels * 3.0]))
        mask = torch.ones_like(table, dtype=torch.bool)
        mask[design.positions[0], 1] = False
        _, _, _, scale = decomp.fit_fold_heads(design, table, mask)
        expected = fit_target_scale(table, list(design.positions), mask)
        self.assertTrue(torch.equal(scale.mean, expected.mean))
        self.assertFalse(torch.equal(scale.mean[1], (scale.mean[0] * 3.0)))

    def test_labels_outside_the_joint_rows_do_not_reach_the_fit(self):         # leakage
        parts = wired_fold()
        baseline = fit_bytes(wired_fit(parts))
        fold = parts.fold
        excluded = set(fold.train_positions) - set(wired_design(parts).positions)
        barred = {
            "excluded": excluded, "purge": set(fold.purge_positions),
            "embargo": set(fold.embargo_positions), "test": set(fold.test_positions),
        }
        for name, positions in barred.items():
            with self.subTest(block=name):
                self.assertTrue(positions)
                changed = wired_fold()
                changed.labels[sorted(positions)] = 1e6
                self.assertEqual(fit_bytes(wired_fit(changed)), baseline)

    def test_a_label_on_a_joint_row_does_reach_the_fit(self):                  # the control
        parts = wired_fold()
        baseline = fit_bytes(wired_fit(parts))
        changed = wired_fold()
        changed.labels[30] += 1.0
        self.assertNotEqual(fit_bytes(wired_fit(changed)), baseline)

    def test_later_months_and_test_histories_do_not_reach_the_fit(self):       # leakage
        parts = wired_fold()
        baseline = fit_bytes(wired_fit(parts))
        fold = parts.fold

        barred = wired_fold()
        for position in (*fold.purge_positions, *fold.embargo_positions, *fold.test_positions):
            barred.cpi_histories[position] = barred.cpi_histories[position] * 7.0
            barred.component_histories[position] = {
                name: series * 7.0 for name, series in barred.component_histories[position].items()
            }
        self.assertEqual(fit_bytes(wired_fit(barred)), baseline)

        # A row reads months at or before origin_month - 1; the origin month and later are free.
        later = wired_fold()
        for position in fold.train_positions:
            future = parts.months[position:]
            cpi = parts.cpi.copy()
            cpi.loc[future] = 1e6
            later.cpi_histories[position] = cpi
            later.component_histories[position] = {}
            for name, series in parts.components.items():
                changed = series.copy()
                changed.loc[future] = 1e6
                later.component_histories[position][name] = changed
        self.assertEqual(fit_bytes(wired_fit(later)), baseline)

    def test_an_in_window_level_does_reach_the_fit(self):                      # the control
        parts = wired_fold()
        baseline = fit_bytes(wired_fit(parts))
        changed = wired_fold()
        changed.cpi_histories[30] = changed.cpi_histories[30].copy()
        changed.cpi_histories[30].iloc[-2] *= 1.01
        self.assertNotEqual(fit_bytes(wired_fit(changed)), baseline)

    def test_both_heads_are_fitted_together(self):                             # D-061, #198's review
        parts = wired_fold()
        design = wired_design(parts)
        _, _, report, scale = wired_fit(parts)
        augmented = np.column_stack([np.ones(len(design.rows)), design.matrix])
        joint = np.linalg.lstsq(augmented, design.labels - float(scale.mean[0]), rcond=None)[0]
        np.testing.assert_allclose((report.intercept, *report.coefficients), joint, rtol=1e-9, atol=1e-9)

        ar_only = np.column_stack([np.ones(len(design.rows)), design.ar_matrix])
        centred = design.labels - float(scale.mean[0])
        ar_solution = np.linalg.lstsq(ar_only, centred, rcond=None)[0]
        sequential = np.linalg.lstsq(design.spread_matrix, centred - ar_only @ ar_solution, rcond=None)[0]
        self.assertGreater(float(np.abs(np.array(report.spread_coefficients) - sequential).max()), 1e-3)

    def test_step_zero_is_the_uncentred_joint_ols_with_a_real_scale(self):     # A-2, PR-10.1
        parts = wired_fold()
        design = wired_design(parts)
        ar_head, decomp_head, _, scale = wired_fit(parts)
        self.assertGreater(float(scale.mean[0]), 1.0)
        self.assertNotAlmostEqual(float(scale.scale[0]), 1.0, places=3)
        torch.manual_seed(0)
        model = STGNN(CausalTCN(6, horizon=1, hidden=4), RGATStack(4), MLPDecoder(4), (0,), scale)
        rows = len(design.rows)
        x = torch.randn(rows, 8, 5, 6)
        x[..., OBSERVED] = 1.0
        pred = model(
            x, torch.tensor([[1], [0]]), torch.zeros(1, dtype=torch.int64),
            linear_terms=linear_terms(
                ar_head, decomp_head,
                torch.from_numpy(design.ar_matrix).float(), torch.from_numpy(design.spread_matrix).float(),
            ),
        ).pred[:, 0]
        augmented = np.column_stack([np.ones(rows), design.matrix])
        ols = augmented @ np.linalg.lstsq(augmented, design.labels, rcond=None)[0]
        torch.testing.assert_close(pred, torch.from_numpy(ols).float(), rtol=2e-4, atol=2e-4)

    def test_a_misaligned_label_column_is_refused(self):
        parts = wired_fold()
        targets = torch.from_numpy(parts.labels).roll(1)
        with self.assertRaises(DecompositionError) as caught:
            decomp.fit_fold_heads(wired_design(parts), targets, torch.isfinite(targets))
        self.assertIn("target column 0", str(caught.exception))

    def test_a_masked_joint_row_is_refused(self):
        parts = wired_fold()
        targets = torch.from_numpy(parts.labels)
        mask = torch.isfinite(targets)
        mask[30] = False
        with self.assertRaises(DecompositionError) as caught:
            decomp.fit_fold_heads(wired_design(parts), targets, mask)
        self.assertIn("[30]", str(caught.exception))

    def test_a_masked_excluded_row_is_allowed(self):
        parts = wired_fold()
        targets = torch.from_numpy(parts.labels)
        mask = torch.isfinite(targets)
        mask[:13] = False
        decomp.fit_fold_heads(wired_design(parts), targets, mask)

    def test_the_design_s_tuned_ar_terms_are_kept(self):                       # DU-005, either outcome
        parts = wired_fold(n_short_lags=2, sd_window=6)
        design = wired_design(parts)
        ar_head, _, report, _ = wired_fit(parts)
        self.assertEqual(tuple(ar_head.names), design.ar_names)
        self.assertEqual(report.ar_names, design.ar_names)
        self.assertIn("sd6", design.ar_names)
        rows = decomp.build_joint_test_rows(
            design, parts.cpi_histories, parts.component_histories,
            fold=parts.fold, labels=parts.labels,
        )
        self.assertEqual(rows.ar_matrix.shape[1], len(design.ar_names))
        first = rows.positions[0]
        expected = build_ar_features(
            parts.cpi_histories[first], origin=parts.fold.month_ends[first], horizon=6, lag_months=1,
            n_short_lags=2, sd_window=6,
        )
        np.testing.assert_array_equal(rows.ar_matrix[0], expected.values)


class OptimizerGroupsWiringTests(unittest.TestCase):
    def test_the_one_builder_agrees_with_the_ar_module_s_grouping(self):       # PR-10.2, D-057, D-064
        parts = wired_fold()
        ar_head, decomp_head, _, _ = wired_fit(parts)
        model = torch.nn.Linear(4, 4)
        optimizer = make_optimizer(model, linear_heads=[ar_head, decomp_head])
        decay = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
        expected = {g.name: g.weight_decay for g in ar_parameter_groups(ar_head, residual_weight_decay=WEIGHT_DECAY)}
        self.assertAlmostEqual(decay[id(ar_head.weight)], expected["ar_weight"], places=12)
        self.assertEqual(decay[id(ar_head.bias)], expected["ar_bias"])
        self.assertEqual(decay[id(decomp_head.weight)], LINEAR_HEAD_WEIGHT_DECAY)
        self.assertEqual(decay[id(model.bias)], 0.0)                           # not ar_parameter_groups' residual decay
        self.assertEqual(decay[id(model.weight)], WEIGHT_DECAY)


class JointTestRowsTests(unittest.TestCase):
    """A test origin is forecast or recorded, never dropped (D-056, DU-004)."""

    def rows(self, parts):
        return decomp.build_joint_test_rows(
            wired_design(parts), parts.cpi_histories, parts.component_histories,
            fold=parts.fold, labels=parts.labels,
        )

    def with_cpi_gap(self, parts, position):
        history = parts.cpi_histories[position]
        parts.cpi_histories[position] = history.drop(history.index[-3])

    def with_component_gap(self, parts, position):
        histories = dict(parts.component_histories[position])
        histories[FOOD_NODE] = histories[FOOD_NODE].drop(histories[FOOD_NODE].index[-3])
        parts.component_histories[position] = histories

    def test_every_test_origin_when_nothing_is_missing(self):
        parts = wired_fold()
        rows = self.rows(parts)
        self.assertEqual(rows.positions, parts.fold.test_positions)
        self.assertEqual(rows.exclusions, ())
        self.assertEqual(rows.ar_matrix.shape, (12, len(ArHead(6).names)))
        self.assertEqual(rows.spread_matrix.shape, (12, 2))

    def test_an_unlabelled_origin_with_a_complete_row_is_still_forecast(self):
        parts = wired_fold()
        parts.labels[list(parts.fold.test_positions)] = np.nan
        self.assertEqual(self.rows(parts).positions, parts.fold.test_positions)

    def test_a_gap_at_an_unlabelled_origin_is_recorded_and_rows_stay_aligned(self):
        for name, add_gap, reason in (
            ("cpi", self.with_cpi_gap, EXCLUSION_INCOMPLETE_HISTORY),
            ("component", self.with_component_gap, EXCLUSION_INCOMPLETE_COMPONENT_HISTORY),
        ):
            with self.subTest(gap=name):
                parts = wired_fold()
                gap = parts.fold.test_positions[5]
                parts.labels[gap] = np.nan
                add_gap(parts, gap)
                rows = self.rows(parts)
                expected = tuple(p for p in parts.fold.test_positions if p != gap)
                self.assertEqual(rows.positions, expected)
                self.assertEqual([e.position for e in rows.exclusions], [gap])
                self.assertEqual(rows.exclusions[0].reason, reason)
                self.assertEqual(rows.exclusions[0].month, parts.months[gap])
                self.assertTrue(rows.exclusions[0].detail)
                for index, position in enumerate(rows.positions):
                    origin = parts.fold.month_ends[position]
                    np.testing.assert_array_equal(
                        rows.ar_matrix[index],
                        build_ar_features(parts.cpi_histories[position], origin=origin, horizon=6, lag_months=1).values,
                    )
                    np.testing.assert_array_equal(
                        rows.spread_matrix[index],
                        build_spread_features(
                            parts.component_histories[position], origin=origin, horizon=6, lag_months=1
                        ).values,
                    )

    def test_a_gap_at_a_labelled_origin_raises(self):
        for add_gap, error in (
            (self.with_cpi_gap, decomp._IncompleteArHistory),
            (self.with_component_gap, decomp._IncompleteComponentHistory),
        ):
            with self.subTest(error=error.__name__):
                parts = wired_fold()
                add_gap(parts, parts.fold.test_positions[5])
                with self.assertRaises(error):
                    self.rows(parts)

    def test_a_cpi_gap_does_not_hide_malformed_components(self):
        parts = wired_fold()
        design = wired_design(parts)
        position = parts.fold.test_positions[5]
        parts.labels[position] = np.nan
        self.with_cpi_gap(parts, position)
        histories = dict(parts.component_histories[position])
        histories[FOOD_NODE] = histories[FOOD_NODE].iloc[::-1]
        parts.component_histories[position] = histories
        with self.assertRaises(DecompositionError):
            decomp.build_joint_test_rows(
                design, parts.cpi_histories, parts.component_histories,
                fold=parts.fold, labels=parts.labels,
            )

    def test_a_component_gap_does_not_hide_a_malformed_cpi_history(self):
        parts = wired_fold()
        design = wired_design(parts)
        position = parts.fold.test_positions[5]
        parts.labels[position] = np.nan
        self.with_component_gap(parts, position)
        parts.cpi_histories[position] = parts.cpi_histories[position].iloc[::-1]
        with self.assertRaises(ArSkipError):
            decomp.build_joint_test_rows(
                design, parts.cpi_histories, parts.component_histories,
                fold=parts.fold, labels=parts.labels,
            )

    def test_gaps_in_both_histories_record_the_cpi_reason_once(self):
        parts = wired_fold()
        position = parts.fold.test_positions[5]
        parts.labels[position] = np.nan
        self.with_cpi_gap(parts, position)
        self.with_component_gap(parts, position)
        exclusions = self.rows(parts).exclusions
        self.assertEqual([e.position for e in exclusions], [position])
        self.assertEqual(exclusions[0].reason, EXCLUSION_INCOMPLETE_HISTORY)

    def test_rows_use_the_lag_the_design_was_built_with(self):
        parts = wired_fold()
        design = wired_design(parts, lag_months=2)
        self.assertEqual(design.lag_months, 2)
        rows = decomp.build_joint_test_rows(
            design, parts.cpi_histories, parts.component_histories,
            fold=parts.fold, labels=parts.labels,
        )
        position = rows.positions[0]
        origin = parts.fold.month_ends[position]
        np.testing.assert_array_equal(
            rows.ar_matrix[0],
            build_ar_features(parts.cpi_histories[position], origin=origin, horizon=6, lag_months=2).values,
        )
        np.testing.assert_array_equal(
            rows.spread_matrix[0],
            build_spread_features(parts.component_histories[position], origin=origin, horizon=6, lag_months=2).values,
        )

    def test_an_ar_design_joined_at_another_lag_raises(self):
        parts = wired_fold()
        ar_design = build_ar_design(
            parts.cpi_histories,
            fold=parts.fold,
            horizon=parts.horizon,
            labels=parts.labels,
            label_known_at=[pd.Timestamp("1989-01-01")] * len(parts.labels),
            lag_months=2,
            **parts.design_options,
        )
        self.assertEqual(ar_design.lag_months, 2)
        with self.assertRaises(DecompositionError) as caught:
            build_joint_design(ar_design, parts.component_histories, lag_months=1)
        self.assertIn("1", str(caught.exception))
        self.assertIn("2", str(caught.exception))

    def test_a_design_from_another_fold_raises(self):
        parts = wired_fold()
        design = wired_design(parts)
        outside = parts.fold.test_positions[0]
        foreign = replace(design, rows=(*design.rows, replace(design.rows[-1], position=outside)))
        with self.assertRaises(DecompositionError) as caught:
            decomp.build_joint_test_rows(
                foreign, parts.cpi_histories, parts.component_histories,
                fold=parts.fold, labels=parts.labels,
            )
        self.assertIn(str(outside), str(caught.exception))

    def test_a_foreign_position_in_neither_window_raises(self):
        parts = wired_fold()
        design = wired_design(parts)
        outside = len(parts.fold.month_ends) + 5
        foreign = replace(design, rows=(*design.rows, replace(design.rows[-1], position=outside)))
        with self.assertRaises(DecompositionError) as caught:
            decomp.build_joint_test_rows(
                foreign, parts.cpi_histories, parts.component_histories,
                fold=parts.fold, labels=parts.labels,
            )
        self.assertIn(str(outside), str(caught.exception))

    def test_gaps_in_both_histories_at_a_labelled_origin_raise_the_cpi_error(self):
        parts = wired_fold()
        position = parts.fold.test_positions[5]
        self.with_cpi_gap(parts, position)
        self.with_component_gap(parts, position)
        with self.assertRaises(decomp._IncompleteArHistory):
            self.rows(parts)

    def test_a_stated_lag_must_match_the_design(self):
        parts = wired_fold()
        design = wired_design(parts, lag_months=2)
        stated = decomp.build_joint_test_rows(
            design, parts.cpi_histories, parts.component_histories,
            fold=parts.fold, labels=parts.labels, lag_months=2,
        )
        omitted = decomp.build_joint_test_rows(
            design, parts.cpi_histories, parts.component_histories,
            fold=parts.fold, labels=parts.labels,
        )
        np.testing.assert_array_equal(stated.ar_matrix, omitted.ar_matrix)
        np.testing.assert_array_equal(stated.spread_matrix, omitted.spread_matrix)
        with self.assertRaises(DecompositionError) as caught:
            decomp.build_joint_test_rows(
                design, parts.cpi_histories, parts.component_histories,
                fold=parts.fold, labels=parts.labels, lag_months=1,
            )
        self.assertIn("1", str(caught.exception))
        self.assertIn("2", str(caught.exception))

    def test_differing_anchors_raise_with_or_without_a_label(self):
        for labelled in (True, False):
            with self.subTest(labelled=labelled):
                parts = wired_fold()
                position = parts.fold.test_positions[5]
                histories = dict(parts.component_histories[position])
                histories[ENERGY_NODE] = histories[ENERGY_NODE].iloc[:-3]
                parts.component_histories[position] = histories
                if not labelled:
                    parts.labels[position] = np.nan
                with self.assertRaises(DecompositionError) as caught:
                    self.rows(parts)
                self.assertIn("anchor", str(caught.exception))

    def test_a_late_cpi_release_raises_on_the_anchor_mismatch(self):
        parts = wired_fold()
        position = parts.fold.test_positions[5]
        parts.cpi_histories[position] = parts.cpi_histories[position].iloc[:-3]
        with self.assertRaises(DecompositionError) as caught:
            self.rows(parts)
        self.assertIn("anchor", str(caught.exception))

    def test_a_test_origin_with_no_history_raises_with_or_without_a_label(self):
        for labelled in (True, False):
            with self.subTest(labelled=labelled):
                parts = wired_fold()
                position = parts.fold.test_positions[5]
                design = wired_design(parts)
                del parts.cpi_histories[position]
                if not labelled:
                    parts.labels[position] = np.nan
                with self.assertRaises(DecompositionError) as caught:
                    decomp.build_joint_test_rows(
                        design, parts.cpi_histories, parts.component_histories,
                        fold=parts.fold, labels=parts.labels,
                    )
                self.assertIn(str(position), str(caught.exception))

    def test_a_short_label_array_raises(self):
        parts = wired_fold()
        with self.assertRaises(DecompositionError):
            decomp.build_joint_test_rows(
                wired_design(parts), parts.cpi_histories, parts.component_histories,
                fold=parts.fold, labels=parts.labels[:-1],
            )

    def test_a_missing_component_history_raises_with_or_without_a_label(self):
        for labelled in (True, False):
            for node in COMPONENT_NODES:
                with self.subTest(labelled=labelled, node=node):
                    parts = wired_fold()
                    position = parts.fold.test_positions[5]
                    del parts.component_histories[position][node]
                    if not labelled:
                        parts.labels[position] = np.nan
                    with self.assertRaises(DecompositionError) as caught:
                        self.rows(parts)
                    self.assertIn(str(position), str(caught.exception))

    def test_malformed_supplied_histories_raise_with_or_without_a_label(self):
        for labelled in (True, False):
            for source, error in (("cpi", ArSkipError), ("component", DecompositionError)):
                for defect in ("duplicate", "reversed", "wrong_type", "infinite", "zero", "negative"):
                    with self.subTest(labelled=labelled, source=source, defect=defect):
                        parts = wired_fold()
                        design = wired_design(parts)
                        position = parts.fold.test_positions[5]
                        if not labelled:
                            parts.labels[position] = np.nan
                        history = (parts.cpi_histories[position] if source == "cpi"
                                   else parts.component_histories[position][FOOD_NODE]).copy()
                        if defect == "duplicate":
                            history = pd.concat([history, history.iloc[-1:]])
                        elif defect == "reversed":
                            history = history.iloc[::-1]
                        elif defect == "wrong_type":
                            history = None
                        else:
                            history.iloc[-3] = {"infinite": np.inf, "zero": 0.0, "negative": -1.0}[defect]
                        if source == "cpi":
                            parts.cpi_histories[position] = history
                        else:
                            parts.component_histories[position][FOOD_NODE] = history
                        with self.assertRaises(error):
                            decomp.build_joint_test_rows(
                                design, parts.cpi_histories, parts.component_histories,
                                fold=parts.fold, labels=parts.labels,
                            )


class TrainedPathTests(unittest.TestCase):
    """The whole wired path for a few updates: both heads and g learn together."""

    NODES, STEPS, FEATURES = 5, 8, 6

    def train(self, target_nodes, *, epochs=2):
        parts = wired_fold()
        design = wired_design(parts)
        rows = list(design.positions)
        labels = torch.from_numpy(parts.labels)
        table = labels.reshape(-1, 1)
        if len(target_nodes) > 1:                  # auxiliaries exist but every one is masked
            auxiliary = torch.full((labels.shape[0], len(target_nodes) - 1), float("nan"), dtype=torch.float64)
            table = torch.cat([table, auxiliary], dim=1)
        mask = torch.isfinite(table)
        ar_head, decomp_head, _, scale = decomp.fit_fold_heads(design, table, mask)
        torch.manual_seed(0)
        model = STGNN(
            CausalTCN(self.FEATURES, horizon=1, hidden=4), RGATStack(4), MLPDecoder(4),
            target_nodes, scale,
        )
        generator = torch.Generator().manual_seed(1)
        x = torch.randn(len(rows), self.STEPS, self.NODES, self.FEATURES, generator=generator)
        x[..., OBSERVED] = 1.0
        edge_index, edge_type = torch.tensor([[1, 2], [0, 0]]), torch.zeros(2, dtype=torch.int64)
        x_ar = torch.from_numpy(design.ar_matrix).float()
        x_spread = torch.from_numpy(design.spread_matrix).float()
        y = torch.nan_to_num(table[rows]).float()
        y_mask = mask[rows]

        def step():
            out = model(x, edge_index, edge_type, linear_terms(ar_head, decomp_head, x_ar, x_spread))
            return supervised_loss(out.pred, y, y_mask, scale, lam=0.2, n_aux=len(target_nodes) - 1)

        heads = (ar_head, decomp_head)
        before = [p.detach().clone() for head in heads for p in head.parameters()]
        optimizer = make_optimizer(model, linear_heads=heads)
        losses = fit_fixed_epochs([model, *heads], step, optimizer, epochs=epochs)
        after = list(p for head in heads for p in head.parameters())
        return SimpleNamespace(
            losses=losses, before=before, after=after, model=model, ar_head=ar_head, decomp_head=decomp_head,
        )

    def test_both_heads_and_g_receive_gradients_and_move(self):
        result = self.train((0,))
        self.assertTrue(all(np.isfinite(result.losses)))
        for name, parameter in (
            ("ar weight", result.ar_head.weight),
            ("ar bias", result.ar_head.bias),
            ("spread weight", result.decomp_head.weight),
            ("g out", result.model.decoder.out.weight),
        ):
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
        for start, end in zip(result.before, result.after):
            self.assertFalse(torch.equal(start, end.detach()))

    def test_masked_auxiliaries_match_cpi_only(self):                          # D-062 with heads attached
        # Weights of the two heads stay bitwise equal after 1, 5 and 20 updates. Only the
        # reported loss can differ, in the last bit, because a float32 sum over [B, K] and over [B, 1] may round differently.
        for epochs in (1, 5, 20):
            with self.subTest(epochs=epochs):
                cpi_only = self.train((0,), epochs=epochs)
                forecast_all = self.train((0, 2, 4), epochs=epochs)
                np.testing.assert_allclose(cpi_only.losses, forecast_all.losses, rtol=1e-5, atol=0)
                for left, right in zip(cpi_only.after, forecast_all.after):
                    self.assertTrue(torch.equal(left, right))


class RecombinationDiagnosticTests(unittest.TestCase):
    def test_recovers_an_exact_blend(self):
        rng = np.random.default_rng(3)
        changes = rng.standard_normal((80, 3))
        weights = np.array([0.78, 0.14, 0.08])
        headline = changes @ weights
        diagnostic = recombination_diagnostic(
            changes, headline, horizon=6,
            headline_coefficient=0.5, food_coefficient=0.1, energy_coefficient=-0.2,
        )
        self.assertAlmostEqual(diagnostic.alpha, 0.78, places=9)
        self.assertAlmostEqual(diagnostic.beta, 0.14, places=9)
        self.assertAlmostEqual(diagnostic.gamma, 0.08, places=9)
        self.assertAlmostEqual(diagnostic.residual_sum_of_squares, 0.0, places=9)

    def test_implied_weights_follow_the_registered_formula(self):
        rng = np.random.default_rng(4)
        changes = rng.standard_normal((50, 3))
        headline = changes @ np.array([0.8, 0.13, 0.07]) + 0.01 * rng.standard_normal(50)
        a, food, energy = 0.62, 0.11, -0.23
        diagnostic = recombination_diagnostic(
            changes, headline, horizon=3,
            headline_coefficient=a, food_coefficient=food, energy_coefficient=energy,
        )
        self.assertAlmostEqual(diagnostic.core_weight, a * diagnostic.alpha - food - energy, places=12)
        self.assertAlmostEqual(diagnostic.food_weight, a * diagnostic.beta + food, places=12)
        self.assertAlmostEqual(diagnostic.energy_weight, a * diagnostic.gamma + energy, places=12)

    def test_rank_deficiency_is_reported(self):
        rng = np.random.default_rng(5)
        column = rng.standard_normal(40)
        changes = np.column_stack([column, column, column])
        diagnostic = recombination_diagnostic(
            changes, column, horizon=6,
            headline_coefficient=1.0, food_coefficient=0.0, energy_coefficient=0.0,
        )
        self.assertTrue(diagnostic.rank_deficient)
        self.assertIn("rank deficient", diagnostic.summary())

    def test_rejects_the_wrong_shape(self):
        with self.assertRaises(DecompositionError) as caught:
            recombination_diagnostic(
                np.zeros((10, 2)), np.zeros(10), horizon=6,
                headline_coefficient=1.0, food_coefficient=0.0, energy_coefficient=0.0,
            )
        self.assertIn("[rows, 3]", str(caught.exception))

    def test_rejects_mismatched_rows(self):
        with self.assertRaises(DecompositionError) as caught:
            recombination_diagnostic(
                np.zeros((10, 3)), np.zeros(9), horizon=6,
                headline_coefficient=1.0, food_coefficient=0.0, energy_coefficient=0.0,
            )
        self.assertIn("expected (10,)", str(caught.exception))


class SyntheticRecoveryTests(unittest.TestCase):
    def test_reversing_energy_spikes_give_a_negative_energy_spread_coefficient(self):
        """An economy where an energy spike this month unwinds over the horizon.

        Energy moves far more than Core, and the part of the move that is
        energy-specific reverses, so headline h months ahead falls back. The
        joint fit must read that as a negative weight on the energy spread.
        """
        horizon, periods = 6, 220
        rng = np.random.default_rng(11)
        months = pd.period_range("1989-01", periods=periods, freq="M")
        ends = pd.date_range("1989-01-31", periods=periods, freq="ME")
        trend = 0.0025
        core_steps = trend + 0.0008 * rng.standard_normal(periods)
        food_steps = trend + 0.0020 * rng.standard_normal(periods)
        shock = 0.030 * rng.standard_normal(periods)
        energy_steps = trend + shock
        core = pd.Series(130.0 * np.exp(np.cumsum(core_steps)), index=months, name=CORE_NODE)
        food = pd.Series(131.0 * np.exp(np.cumsum(food_steps)), index=months, name=FOOD_NODE)
        energy = pd.Series(97.0 * np.exp(np.cumsum(energy_steps)), index=months, name=ENERGY_NODE)
        headline_steps = 0.80 * core_steps + 0.13 * food_steps + 0.07 * energy_steps
        cpi = pd.Series(127.0 * np.exp(np.cumsum(headline_steps)), index=months, name=CPI)

        window = spread_window(horizon)
        # The label: the next h months' annualised headline change, which unwinds the
        # energy-specific part of the trailing window's spike.
        logs = np.log(cpi.to_numpy(dtype=float))
        spike = np.convolve(shock, np.ones(window), mode="full")[: periods]
        labels = np.full(periods, np.nan)
        for index in range(periods - horizon):
            labels[index] = (ANNUALISATION / horizon) * (logs[index + horizon] - logs[index])
            labels[index] -= 0.07 * (ANNUALISATION / horizon) * spike[index]
        labels = np.nan_to_num(labels, nan=0.0)

        fold = synthetic_fold(ends, horizon, train_months=periods - 40)
        ar_design = build_ar_design(
            {p: cpi.loc[:months[p]] for p in fold.train_positions},
            fold=fold, horizon=horizon, labels=labels,
            label_known_at=[pd.Timestamp("1989-01-01")] * periods, lag_months=1,
        )
        histories = {
            p: {CORE_NODE: core.loc[:months[p]], FOOD_NODE: food.loc[:months[p]],
                ENERGY_NODE: energy.loc[:months[p]]}
            for p in fold.train_positions
        }
        design = build_joint_design(ar_design, histories, lag_months=1)
        self.assertGreater(len(design.rows), 100)
        _, _, report = fit_joint_heads(design, target_mean=0.0)
        energy_coefficient = report.spread_coefficients[0]
        self.assertLess(
            energy_coefficient, 0.0,
            f"energy spread coefficient should be negative, got {energy_coefficient}",
        )


class PublicationLagTests(unittest.TestCase):
    """L_s = 1 for the three components, by measurement against CPIAUCNS (D-055).

    The frozen table carries a lag for CPIAUCNS only. These tests enforce the
    equality the components' lag is read from, so it is measured rather than
    assumed.
    """

    @classmethod
    def setUpClass(cls):
        frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
        cls.headline_lag = frozen["series"][CPI]["publication_lag_months"]
        cls.frozen = frozen

    def test_the_components_are_absent_from_the_frozen_series_table(self):
        """If one is added later, the measured lag stops being the right source."""
        for series in COMPONENT_NODES:
            self.assertNotIn(series, self.frozen["series"])
            self.assertIn(series, self.frozen["node_set"]["route_a_not_nodes"])

    def test_each_component_shares_cpiaucns_first_release_date(self):
        """Every contemporaneously released component month carries CPIAUCNS's date."""
        headline = first_release_by_month(CPI)
        for series in COMPONENT_NODES:
            releases = first_release_by_month(series)
            contemporaneous = releases.loc[releases.index > PROXY_LAST_MONTH]
            self.assertEqual(len(contemporaneous), 349, series)
            shared = contemporaneous.index.intersection(headline.index)
            self.assertEqual(len(shared), len(contemporaneous), series)
            mismatched = [
                str(month) for month in shared
                if contemporaneous.loc[month] != headline.loc[month]
            ]
            self.assertEqual(mismatched, [], f"{series} releases differ from {CPI}")

    def test_only_core_and_energy_carry_a_back_filled_block(self):
        """Food is contemporaneous throughout; Core and Energy are not before 1996-11."""
        for series in COMPONENT_NODES:
            releases = first_release_by_month(series)
            backfilled = releases.loc[
                (releases.index <= PROXY_LAST_MONTH) & (releases == COMPONENT_FIRST_RELEASE)
            ]
            if series == FOOD_NODE:
                self.assertEqual(len(backfilled), 0)
                self.assertEqual(releases.index.min(), pd.Period("1990-01", "M"))
                self.assertEqual(releases.min(), first_release_by_month(CPI).min())
            else:
                self.assertEqual(len(backfilled), 82, series)
                self.assertEqual(backfilled.index.min(), pd.Period("1990-01", "M"), series)
                self.assertEqual(backfilled.index.max(), PROXY_LAST_MONTH, series)

    def test_the_headline_lag_is_one_month(self):
        self.assertEqual(self.headline_lag, 1)

    def test_a_release_lands_in_the_month_after_its_reference_month(self):
        """What L_s = 1 means: the first release is never inside the reference month."""
        for series in (CPI, *COMPONENT_NODES):
            releases = first_release_by_month(series)
            releases = releases.loc[releases > COMPONENT_FIRST_VINTAGE]
            early = [
                str(month) for month, known in releases.items()
                if pd.Timestamp(known).to_period("M") <= month
            ]
            self.assertEqual(early, [], f"{series} released inside its own reference month")


class TestPeriodIsolationTests(unittest.TestCase):
    """No origin from 2010 on depends on a proxied vintage or loses a spread row."""

    @classmethod
    def setUpClass(cls):
        frame = component_level_events()
        cls.histories = {}
        for series in (CPI, *COMPONENT_NODES):
            rows = frame.loc[frame["series"].eq(series)]
            cls.histories[series] = rows.reset_index(drop=True)

    def asof(self, series, origin):
        rows = self.histories[series]
        visible = rows.loc[(rows["known_at"] <= origin) & (rows["period_end"] <= origin)]
        visible = visible.sort_values(["period_end", "known_at"]).drop_duplicates(
            "period_end", keep="last"
        )
        index = pd.PeriodIndex(pd.DatetimeIndex(visible["period_end"]), freq="M")
        return pd.Series(visible["value"].to_numpy(dtype=float), index=index, name=series).sort_index()

    def test_every_test_period_origin_builds_a_row_at_every_horizon(self):
        """Only the snapshot's own 2025-10 hole stops one, and it stops the AR head too."""
        origins = [end for end in MONTH_ENDS if end >= TEST_PERIOD_START]
        self.assertEqual(len(origins), 192)
        for origin in origins[::6] + origins[-2:]:
            histories = {series: self.asof(series, origin) for series in COMPONENT_NODES}
            for horizon in AR_HORIZONS:
                if origin == SNAPSHOT_GAP_ORIGIN:
                    with self.assertRaises(DecompositionError) as caught:
                        build_spread_features(
                            histories, origin=origin, horizon=horizon, lag_months=1
                        )
                    self.assertIn(str(SNAPSHOT_GAP_MONTH), str(caught.exception))
                    continue
                vector = build_spread_features(
                    histories, origin=origin, horizon=horizon, lag_months=1
                )
                expected = origin.to_period("M") - 1
                if expected == SNAPSHOT_GAP_MONTH:
                    expected = SNAPSHOT_GAP_MONTH - 1    # the gap moves the anchor back
                self.assertEqual(vector.anchor, expected)
                self.assertTrue(bool(np.isfinite(vector.values).all()))

    def test_the_snapshot_gap_moves_the_anchor_back_rather_than_being_healed(self):
        origin = pd.Timestamp("2025-11-30")
        histories = {series: self.asof(series, origin) for series in COMPONENT_NODES}
        vector = build_spread_features(histories, origin=origin, horizon=6, lag_months=1)
        self.assertEqual(vector.anchor, pd.Period("2025-09", "M"))
        self.assertNotIn(SNAPSHOT_GAP_MONTH, vector.months)

    def test_the_only_test_period_failure_already_blocks_the_ar_head(self):
        """The decomposition head costs the test period nothing of its own."""
        headline = self.asof(CPI, SNAPSHOT_GAP_ORIGIN)
        with self.assertRaises(ArSkipError) as caught:
            build_ar_features(
                headline, origin=SNAPSHOT_GAP_ORIGIN, horizon=6, lag_months=1
            )
        self.assertIn(str(SNAPSHOT_GAP_MONTH), str(caught.exception))

    def test_no_test_period_row_reads_a_month_published_after_its_origin(self):
        for origin in (pd.Timestamp("2011-01-31"), pd.Timestamp("2018-06-30"),
                       pd.Timestamp("2025-09-30")):
            histories = {series: self.asof(series, origin) for series in COMPONENT_NODES}
            vector = build_spread_features(histories, origin=origin, horizon=12, lag_months=1)
            for series in COMPONENT_NODES:
                rows = self.histories[series]
                reference = pd.PeriodIndex(pd.DatetimeIndex(rows["period_end"]), freq="M")
                for month in vector.months:
                    released = rows.loc[reference == month, "known_at"]
                    self.assertTrue(bool((released <= origin).any()), f"{series} {month}")

    def test_the_proxy_window_ends_before_the_validation_period(self):
        """The 1996-12-13 back-fill covers development-sample origins only (DU-001)."""
        self.assertLess(PROXY_LAST_MONTH.to_timestamp(), pd.Timestamp("2000-01-01"))
        self.assertLess(COMPONENT_FIRST_RELEASE, TEST_PERIOD_START)
        proxied = [
            end for end in MONTH_ENDS
            if end < COMPONENT_FIRST_RELEASE and end >= pd.Timestamp("1990-08-31")
        ]
        self.assertEqual(proxied[0], pd.Timestamp("1990-08-31"))
        self.assertEqual(proxied[-1], pd.Timestamp("1996-11-30"))
        self.assertEqual(len(proxied), 76)

    def test_the_first_grid_origins_genuinely_lack_a_component_window(self):
        """Without the proxy nothing before 1996-12 builds; measured, not assumed."""
        for origin in (pd.Timestamp("1990-01-31"), pd.Timestamp("1996-11-30")):
            histories = {series: self.asof(series, origin) for series in COMPONENT_NODES}
            with self.assertRaises(DecompositionError):
                build_spread_features(histories, origin=origin, horizon=6, lag_months=1)
        late = pd.Timestamp("1996-12-31")
        histories = {series: self.asof(series, late) for series in COMPONENT_NODES}
        self.assertEqual(
            build_spread_features(histories, origin=late, horizon=6, lag_months=1).anchor,
            pd.Period("1996-11", "M"),
        )


if __name__ == "__main__":
    unittest.main()
