"""Task 4.2.4a: the CPI own-history AR head and the encoder skip path.

Expectations are written from the plan's definitions (EX-02 to EX-07) and from
hand computation, not from the module. The real-snapshot tests read
``data/derived-v5/master_events.csv`` and the verified pre-window CPI bundle through as-of selection of
their own, because the vintage rule is the caller's responsibility: the module
under test only ever sees an already-selected raw history.
"""
import unittest
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from abacus_core.experiment_contracts import last_label_eligible_origin
from abacus_core.model import ar_skip
from abacus_core.model.ar_skip import (
    ANNUALISATION, AR_HORIZONS, AR_WEIGHT_DECAY_SCALE, ArHead, ArOrigin,
    ArSkipError, ar_parameter_groups, build_ar_design, build_ar_features, build_ar_matrix,
    compose_prediction, cpi_position, fit_ar_head, skip_features,
)
from abacus_core.model.dataset import WindowDataset
from abacus_core.model.cpi_history import load_cpi_lookback, verify_cpi_lookback_source
from abacus_core.model.invariants import assert_no_future_dependence
from abacus_core.model.rgat import RGATStack, node_present_by_step
from abacus_core.model.tcn import CausalTCN
from abacus_core.model.tensors import FEATURE_NAMES, OBSERVED, build_panel_tensor, fit_node_scaler
from abacus_core.timing import FoldWindow, TimingPolicy, build_monthly_folds

ROOT = Path(__file__).resolve().parents[2]
MASTER_EVENTS = ROOT / "data/derived-v5/master_events.csv"
CPI = "CPIAUCNS"

#: The pre-registration's grid: 432 months from 1990-01 to 2025-12.
MONTH_ENDS = pd.date_range("1990-01-31", periods=432, freq="ME")
#: The 312 scheduled forecast origins: every month from 2000-01 to 2025-12.
SCHEDULED_ORIGINS = pd.date_range("2000-01-31", periods=312, freq="ME")

#: The plan's verified preflight inventory for this snapshot.
FOLD0_LABEL_ELIGIBLE = {1: 116, 3: 114, 6: 109, 12: 97}


def monthly_history(values, *, start="2000-01", name=CPI) -> pd.Series:
    months = pd.period_range(start, periods=len(values), freq="M")
    return pd.Series(np.asarray(values, dtype=float), index=months, name=name)


def constant_growth(start="2000-01", periods=48, rate=0.005, base=100.0) -> pd.Series:
    """A series whose monthly log change is exactly ``log(1 + rate)`` every month."""
    return monthly_history([base * (1.0 + rate) ** step for step in range(periods)], start=start)


def level_events(levels: pd.Series, *, release_days=13) -> pd.DataFrame:
    """One release per reference month, dated ``release_days`` after the month end."""
    end = pd.Series(levels.index.to_timestamp(how="end")).dt.normalize()
    return pd.DataFrame({
        "period_end": end,
        "known_at": end + pd.Timedelta(days=release_days),
        "value": levels.to_numpy(dtype=float),
    })


def asof_history(events: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    """Caller-side vintage selection: the levels known at ``origin``, ref months up to it.

    The publication lag is deliberately NOT applied here — the module applies
    the frozen ``lag_months`` cutoff itself, and one of the tests exists to
    prove it does.
    """
    visible = events.loc[(events["known_at"] <= origin) & (events["period_end"] <= origin)]
    visible = visible.sort_values(["period_end", "known_at"]).drop_duplicates("period_end", keep="last")
    index = pd.PeriodIndex(pd.DatetimeIndex(visible["period_end"]), freq="M")
    return pd.Series(visible["value"].to_numpy(dtype=float), index=index, name=CPI).sort_index()


def synthetic_fold(month_ends, horizon, *, train_months=60, purge_months=None, fold_id=0) -> FoldWindow:
    """A hand-built fold with the pre-registration's geometry, for membership tests."""
    purge = horizon if purge_months is None else purge_months
    embargo = max(3, horizon - 1)
    train = tuple(range(train_months))
    purge_positions = tuple(range(train_months, train_months + purge))
    embargo_positions = tuple(range(train_months + purge, train_months + purge + embargo))
    test = tuple(range(train_months + purge + embargo, train_months + purge + embargo + 12))
    identity = sha256(f"task-4.2.4a test policy h={horizon} fold={fold_id}".encode()).hexdigest()
    return FoldWindow(
        train_positions=train,
        validation_positions=(),
        test_positions=test,
        purge_positions=purge_positions,
        embargo_positions=embargo_positions,
        month_ends=tuple(pd.Timestamp(value) for value in month_ends),
        policy_identity=identity,
        fold_id=fold_id,
    )


def fold_histories(fold: FoldWindow, builder) -> dict[int, pd.Series]:
    """One as-of history per training position, from that position's own month end."""
    return {position: builder(fold.month_ends[position]) for position in fold.train_positions}


@lru_cache(maxsize=1)
def cpi_level_events() -> pd.DataFrame:
    """CPIAUCNS finite level events from the published snapshot, all vintages.

    The same rows the notebook's ``cpi_level_events`` is built from: the series
    filtered to ``state == 'finite'`` with a present value.
    """
    if not MASTER_EVENTS.is_file():
        raise AssertionError(f"the published snapshot is missing: {MASTER_EVENTS}")
    frame = pd.read_csv(MASTER_EVENTS, usecols=["series", "period_end", "known_at", "value", "state"])
    frame = frame.loc[
        frame["series"].eq(CPI) & frame["state"].eq("finite") & frame["value"].notna(),
        ["period_end", "known_at", "value"],
    ].copy()
    for column in ("period_end", "known_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
    lookback = load_cpi_lookback(ROOT / "data/cpi-lookback.json")
    frame = pd.concat([lookback[frame.columns], frame], ignore_index=True)
    return frame.sort_values(["period_end", "known_at"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def real_folds() -> dict[int, tuple[FoldWindow, ...]]:
    """The pre-registration's 26 rolling folds per horizon, from shared-core timing.

    Rebuilt here rather than imported from the notebook because the notebook's
    builder is its own; the assertions below pin the one property the AR work
    depends on (the same 12-month test blocks on the same grid).
    """
    folds = {}
    for horizon in AR_HORIZONS:
        policy = TimingPolicy(
            mode="rolling",
            rolling_window_years=10,
            validation_months=0,
            test_months=12,
            embargo_months=max(3, horizon - 1),
            purge_months=horizon,
            stage_id="3.1.2",
            rolling_status="verified",
        )
        folds[horizon] = build_monthly_folds(MONTH_ENDS, policy, n_folds=None)
    return folds


class FeatureArithmeticTests(unittest.TestCase):
    """Hand-computed levels, the fixed column order and the annualised units."""

    def setUp(self):
        self.levels = np.array([100.0 * 1.004 ** step * (1.0 + 0.002 * (step % 5)) for step in range(48)])
        self.history = monthly_history(self.levels)
        self.origin = pd.Timestamp("2002-12-31")
        self.anchor = pd.Period("2002-11", freq="M")

    def expected_columns(self, horizon):
        months = pd.period_range(self.anchor - 12, self.anchor, freq="M")
        window = self.history.reindex(months).to_numpy(dtype=float)
        logs = np.log(window)
        changes = ANNUALISATION * np.diff(logs)
        columns = [("d0", changes[-1]), ("d1", changes[-2]), ("d2", changes[-3])]
        for lag in {1: (12,), 3: (3, 12), 6: (6, 12), 12: (6, 12)}[horizon]:
            columns.append((f"c{lag}", (ANNUALISATION / lag) * (logs[-1] - logs[-1 - lag])))
        columns.append(("sd12", float(changes.std(ddof=1))))
        month = float(self.origin.month)
        for harmonic, name in ((1, "1"), (2, "2")):
            angle = 2.0 * np.pi * harmonic * month / 12.0
            columns.append((f"sin_{name}", float(np.sin(angle))))
            columns.append((f"cos_{name}", float(np.cos(angle))))
        return columns

    def test_low_level_options_match_hand_computed_rows_and_parse(self):
        window = self.history.reindex(pd.period_range(self.anchor - 12, self.anchor, freq="M")).to_numpy()
        changes = 1200 * np.diff(np.log(window))
        for horizon in AR_HORIZONS:
            for lags in (1, 4, 12):
                for sd in (2, 6):
                    with self.subTest(horizon=horizon, lags=lags, sd=sd):
                        row = build_ar_features(self.history, origin=self.origin, horizon=horizon,
                                                lag_months=1, n_short_lags=lags, sd_window=sd)
                        expected = self.expected_columns(horizon)
                        expected = [(f"d{i}", changes[-1-i]) for i in range(lags)] + expected[3:]
                        expected[-5] = (f"sd{sd}", changes[-sd:].std(ddof=1))
                        np.testing.assert_allclose(row.values, [v for _, v in expected], rtol=1e-12, atol=1e-12)
                        self.assertEqual(ar_skip.parse_ar_feature_names(row.names, horizon), (lags, sd))

    def test_options_and_invalid_feature_orders_are_refused(self):
        for kwargs in ({"n_short_lags": 0}, {"n_short_lags": 13}, {"n_short_lags": True},
                       {"sd_window": 1}, {"sd_window": 13}, {"sd_window": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ArSkipError):
                ar_skip.ar_feature_names(1, **kwargs)
        names = ar_skip.ar_feature_names(1)
        for invalid in (("d0", "d2", *names[2:]), (*names[:4], "sd13", *names[5:]),
                        (*names[:4], "sd1", *names[5:])):
            with self.subTest(names=invalid), self.assertRaises(ArSkipError):
                ar_skip.parse_ar_feature_names(invalid, 1)

    def test_column_order_is_exactly_the_registered_order(self):
        self.assertEqual(ar_skip.FEATURE_NAMES_BY_HORIZON[1], (
            "d0", "d1", "d2", "c12", "sd12", "sin_1", "cos_1", "sin_2", "cos_2",
        ))
        self.assertEqual(ar_skip.FEATURE_NAMES_BY_HORIZON[3], (
            "d0", "d1", "d2", "c3", "c12", "sd12", "sin_1", "cos_1", "sin_2", "cos_2",
        ))
        self.assertEqual(ar_skip.FEATURE_NAMES_BY_HORIZON[6], (
            "d0", "d1", "d2", "c6", "c12", "sd12", "sin_1", "cos_1", "sin_2", "cos_2",
        ))
        self.assertEqual(ar_skip.FEATURE_NAMES_BY_HORIZON[12], ar_skip.FEATURE_NAMES_BY_HORIZON[6])
        self.assertEqual(ar_skip.ar_feature_names(12).count("c12"), 1, "h=12 must not carry c12 twice")
        self.assertEqual(ar_skip.ar_feature_names(12).count("c6"), 1)

    def test_every_horizon_matches_a_hand_computation(self):
        for horizon in AR_HORIZONS:
            with self.subTest(horizon=horizon):
                vector = build_ar_features(self.history, origin=self.origin, horizon=horizon, lag_months=1)
                expected = self.expected_columns(horizon)
                self.assertEqual(vector.names, tuple(name for name, _ in expected))
                self.assertEqual(len(vector.names), 9 if horizon == 1 else 10)
                self.assertEqual(vector.anchor, self.anchor)
                self.assertEqual(vector.cutoff, pd.Period("2002-11", freq="M"))
                self.assertEqual(len(vector.months), 13)
                np.testing.assert_allclose(
                    vector.values, [value for _, value in expected], rtol=1e-12, atol=1e-12,
                )

    def test_levels_span_thirteen_consecutive_months_ending_at_the_anchor(self):
        vector = build_ar_features(self.history, origin=self.origin, horizon=6, lag_months=1)
        self.assertEqual(vector.months, tuple(pd.period_range("2001-11", "2002-11", freq="M")))

    def test_constant_growth_gives_one_annualised_rate_in_every_inflation_column(self):
        vector = build_ar_features(constant_growth(), origin=pd.Timestamp("2002-12-31"), horizon=12,
                                   lag_months=1)
        expected = ANNUALISATION * np.log(1.005)
        inflation_columns = {"d0", "d1", "d2", "c6", "c12"}
        self.assertEqual(set(vector.names) - inflation_columns,
                         {"sd12", "sin_1", "cos_1", "sin_2", "cos_2"})
        for name, value in zip(vector.names, vector.values):
            if name in inflation_columns:
                with self.subTest(column=name):
                    self.assertAlmostEqual(value, expected, places=9)
        self.assertAlmostEqual(float(vector.values[vector.names.index("sd12")]), 0.0, delta=1e-9)

    def test_volatility_is_the_sample_standard_deviation_of_twelve_changes(self):
        months = pd.period_range(self.anchor - 12, self.anchor, freq="M")
        logs = np.log(self.history.reindex(months).to_numpy(dtype=float))
        changes = ANNUALISATION * np.diff(logs)
        self.assertEqual(changes.size, 12)
        vector = build_ar_features(self.history, origin=self.origin, horizon=6, lag_months=1)
        sd12 = float(vector.values[vector.names.index("sd12")])
        self.assertAlmostEqual(sd12, float(changes.std(ddof=1)), places=12)
        self.assertNotAlmostEqual(sd12, float(changes.std(ddof=0)), places=6)
        self.assertAlmostEqual(sd12, float(np.sqrt(((changes - changes.mean()) ** 2).sum() / 11.0)),
                               places=12)

    def test_fourier_terms_are_the_origin_month_and_use_the_existing_helper(self):
        from abacus_core.model.tensors import fourier2

        vector = build_ar_features(self.history, origin=self.origin, horizon=6, lag_months=1)
        calendar = vector.values[-4:]
        origin_terms = fourier2(pd.PeriodIndex([self.origin.to_period("M")], freq="M"))[0]
        anchor_terms = fourier2(pd.PeriodIndex([self.anchor], freq="M"))[0]
        np.testing.assert_allclose(calendar, origin_terms, rtol=0.0, atol=0.0)
        self.assertFalse(np.allclose(calendar, anchor_terms),
                         "the calendar terms belong to the forecast origin, not the anchor")

    def test_unsupported_horizon_is_refused(self):
        for horizon in (0, 2, 24, 6.0, "6", None):
            with self.subTest(horizon=horizon):
                with self.assertRaises(ArSkipError):
                    build_ar_features(self.history, origin=self.origin, horizon=horizon, lag_months=1)


class AnchorAndVintageTests(unittest.TestCase):
    """The anchor follows the frozen lag and the actual publication dates."""

    def setUp(self):
        self.levels = pd.Series(
            [100.0 + step for step in range(40)],
            index=pd.period_range("2000-01", periods=40, freq="M"),
            name=CPI,
        )
        self.events = level_events(self.levels)
        self.origin = pd.Timestamp("2003-03-31")

    def test_the_anchor_never_passes_the_lag_cutoff(self):
        # The origin month's own level is published inside the month here, so it is
        # visible in this frame; the frozen lag still keeps it out of the row.
        events = self.events.copy()
        events.loc[events["period_end"].eq(self.origin), "known_at"] = self.origin - pd.Timedelta(days=1)
        history = asof_history(events, self.origin)
        self.assertEqual(history.index[-1], pd.Period("2003-03", freq="M"))
        vector = build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)
        self.assertEqual(vector.cutoff, pd.Period("2003-02", freq="M"))
        self.assertEqual(vector.anchor, pd.Period("2003-02", freq="M"))
        without_origin_month = history.loc[:pd.Period("2003-02", freq="M")]
        np.testing.assert_array_equal(
            vector.values,
            build_ar_features(without_origin_month, origin=self.origin, horizon=6, lag_months=1).values,
        )

    def test_a_late_release_moves_the_anchor_back(self):
        events = self.events.copy()
        late = events["period_end"].eq(pd.Timestamp("2003-02-28"))
        events.loc[late, "known_at"] = pd.Timestamp("2003-04-10")     # after this origin
        history = asof_history(events, self.origin)
        vector = build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)
        self.assertEqual(vector.anchor, pd.Period("2003-01", freq="M"),
                         "an unpublished reference month must not be the anchor")

    def test_the_release_date_boundary_is_inclusive_at_the_origin(self):
        events = self.events.copy()
        on_time = events["period_end"].eq(pd.Timestamp("2003-02-28"))
        events.loc[on_time, "known_at"] = self.origin             # published exactly at the origin
        history = asof_history(events, self.origin)
        vector = build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)
        self.assertEqual(vector.anchor, pd.Period("2003-02", freq="M"))

    def test_a_zero_lag_still_refuses_an_unpublished_reference_month(self):
        events = self.events.copy()
        events.loc[events["period_end"].eq(pd.Timestamp("2003-03-31")), "known_at"] = pd.Timestamp("2003-04-14")
        history = asof_history(events, self.origin)
        vector = build_ar_features(history, origin=self.origin, horizon=6, lag_months=0)
        self.assertEqual(vector.anchor, pd.Period("2003-02", freq="M"))

    def test_post_origin_releases_and_revisions_cannot_change_the_row(self):
        history = asof_history(self.events, self.origin)
        before = build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)

        revised = self.events.copy()
        later = revised["period_end"].ge(pd.Timestamp("2003-03-31"))
        revised.loc[later, "value"] = revised.loc[later, "value"] + 25.0
        revised.loc[later, "known_at"] = pd.Timestamp("2003-05-20")
        extra = pd.DataFrame({
            "period_end": [pd.Timestamp("2003-04-30"), pd.Timestamp("2003-05-31")],
            "known_at": [pd.Timestamp("2003-05-14"), pd.Timestamp("2003-06-13")],
            "value": [500.0, 505.0],
        })
        rebuilt = build_ar_features(
            asof_history(pd.concat([revised, extra], ignore_index=True), self.origin),
            origin=self.origin, horizon=6, lag_months=1,
        )
        np.testing.assert_array_equal(before.values, rebuilt.values)

    def test_the_fit_input_is_built_from_the_callers_own_as_of_history(self):
        # Training rows must see what a test row at the same origin would see, so a
        # history selected at a later date can never be substituted for an earlier one.
        early = asof_history(self.events, pd.Timestamp("2003-01-31"))
        late_ = asof_history(self.events, self.origin)
        early_row = build_ar_features(early, origin=pd.Timestamp("2003-01-31"), horizon=6, lag_months=1)
        late_row = build_ar_features(late_, origin=pd.Timestamp("2003-01-31"), horizon=6, lag_months=1)
        self.assertEqual(early_row.anchor, pd.Period("2002-12", freq="M"))
        np.testing.assert_array_equal(early_row.values, late_row.values)


class MissingHistoryTests(unittest.TestCase):
    """Missing history raises, and never becomes a filled or zero contribution."""

    def setUp(self):
        self.levels = pd.Series(
            [100.0 + step for step in range(48)],
            index=pd.period_range("2000-01", periods=48, freq="M"),
            name=CPI,
        )
        self.origin = pd.Timestamp("2003-12-31")

    def test_too_early_an_origin_names_the_missing_months(self):
        with self.assertRaises(ArSkipError) as caught:
            build_ar_features(self.levels, origin=pd.Timestamp("2000-06-30"), horizon=6, lag_months=1)
        self.assertIn("2000-06-30", str(caught.exception))
        self.assertIn("missing", str(caught.exception))

    def test_no_admissible_month_at_all_is_reported_as_such(self):
        with self.assertRaises(ArSkipError) as caught:
            build_ar_features(self.levels, origin=pd.Timestamp("2000-01-31"), horizon=1, lag_months=1)
        self.assertIn("no admissible published reference month", str(caught.exception))

    def test_an_internal_gap_is_named_and_never_compressed_away(self):
        history = self.levels.drop(pd.Period("2003-06", freq="M"))
        with self.assertRaises(ArSkipError) as caught:
            build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)
        self.assertIn("2003-06", str(caught.exception))

    def test_a_missing_month_is_not_healed_by_an_older_anchor(self):
        # 2003-02 is unobserved; the anchor must stay at the latest admissible month.
        history = self.levels.drop(pd.Period("2003-02", freq="M"))
        with self.assertRaises(ArSkipError) as caught:
            build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)
        self.assertIn("2003-02", str(caught.exception))

    def test_nonpositive_and_nonfinite_levels_are_refused(self):
        for bad in (0.0, -1.0, np.inf):
            with self.subTest(value=bad):
                history = self.levels.copy()
                history.loc[pd.Period("2003-11", freq="M")] = bad
                with self.assertRaises(ArSkipError):
                    build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)

    def test_malformed_indices_are_refused(self):
        cases = {
            "not monthly": pd.Series(
                [1.0, 2.0], index=pd.to_datetime(["2003-01-01", "2003-02-01"])
            ),
            "unsorted": self.levels.iloc[::-1],
            "duplicated": pd.concat([self.levels, self.levels.iloc[[-1]]]),
            "empty": pd.Series(dtype=float, index=pd.PeriodIndex([], freq="M")),
            "not a series": self.levels.to_numpy(),
        }
        for label, history in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ArSkipError):
                    build_ar_features(history, origin=self.origin, horizon=6, lag_months=1)

    def test_a_negative_lag_is_refused(self):
        with self.assertRaises(ArSkipError):
            build_ar_features(self.levels, origin=self.origin, horizon=6, lag_months=-1)

    def test_the_forecast_interface_raises_instead_of_returning_a_short_matrix(self):
        good = self.levels
        broken = self.levels.drop(pd.Period("2003-06", freq="M"))
        entries = [
            ArOrigin(position=0, origin=pd.Timestamp("2003-11-30"), history=good),
            ArOrigin(position=1, origin=pd.Timestamp("2003-12-31"), history=broken),
        ]
        with self.assertRaises(ArSkipError) as caught:
            build_ar_matrix(entries, horizon=6, lag_months=1)
        self.assertIn("2003-06", str(caught.exception))
        # The same entries, complete, do produce the matrix.
        matrix = build_ar_matrix(
            [ArOrigin(position=0, origin=pd.Timestamp("2003-11-30"), history=good),
             ArOrigin(position=1, origin=pd.Timestamp("2003-12-31"), history=good)],
            horizon=6, lag_months=1,
        )
        self.assertEqual(matrix.values.shape, (2, 10))
        self.assertEqual(matrix.positions, (0, 1))
        self.assertEqual(matrix.anchors, (pd.Period("2003-10", freq="M"), pd.Period("2003-11", freq="M")))


class PermanentGapTests(unittest.TestCase):
    """October 2025 was never published: the strict builder must say so."""

    def synthetic_missing_october(self) -> pd.Series:
        months = pd.period_range("2010-01", "2025-12", freq="M")
        values = [300.0 + 0.1 * step for step in range(len(months))]
        history = pd.Series(values, index=months, name=CPI)
        return history.drop(pd.Period("2025-10", freq="M"))

    def test_a_synthetic_missing_october_2025_raises_at_december(self):
        history = self.synthetic_missing_october()
        with self.assertRaises(ArSkipError) as caught:
            build_ar_features(history, origin=pd.Timestamp("2025-12-31"), horizon=6, lag_months=1)
        message = str(caught.exception)
        self.assertIn("2025-10", message)
        self.assertIn("2025-12-31", message)
        self.assertIn("anchor 2025-11", message)

    def test_a_synthetic_missing_october_2025_still_leaves_november_usable(self):
        # At the 2025-11 origin the nominal cutoff month is the missing one, so the
        # anchor legitimately falls back to 2025-09 and the window is complete.
        history = self.synthetic_missing_october()
        vector = build_ar_features(history, origin=pd.Timestamp("2025-11-30"), horizon=6, lag_months=1)
        self.assertEqual(vector.anchor, pd.Period("2025-09", freq="M"))

    def test_the_snapshot_has_no_usable_october_2025_level(self):
        events = cpi_level_events()
        october = events.loc[events["period_end"].eq(pd.Timestamp("2025-10-31"))]
        self.assertTrue(october.empty, "October 2025 must have no finite level in any vintage")
        for month in ("2025-09-30", "2025-11-30"):
            with self.subTest(present_month=month):
                self.assertFalse(events.loc[events["period_end"].eq(pd.Timestamp(month))].empty)

    def test_december_2025_required_history_raises_on_the_real_snapshot(self):
        events = cpi_level_events()
        origin = pd.Timestamp("2025-12-31")
        history = asof_history(events, origin)
        self.assertEqual(history.index.max(), pd.Period("2025-11", freq="M"))
        for horizon in AR_HORIZONS:
            with self.subTest(horizon=horizon):
                with self.assertRaises(ArSkipError) as caught:
                    build_ar_features(history, origin=origin, horizon=horizon, lag_months=1)
                self.assertIn("2025-10", str(caught.exception))
                self.assertIn("anchor 2025-11", str(caught.exception))

    def test_no_other_scheduled_origin_loses_its_history_on_the_real_snapshot(self):
        events = cpi_level_events()
        failures = []
        for origin in SCHEDULED_ORIGINS:
            history = asof_history(events, origin)
            try:
                build_ar_features(history, origin=origin, horizon=1, lag_months=1)
            except ArSkipError as error:
                failures.append((str(origin.date()), str(error)))
        self.assertEqual(len(SCHEDULED_ORIGINS), 312)
        self.assertEqual([month for month, _ in failures], ["2025-12-31"], failures)
        self.assertIn("2025-10", failures[0][1])


class FitMembershipTests(unittest.TestCase):
    """Which training rows the AR fit may read, and how exclusions are reported."""

    def setUp(self):
        self.month_ends = pd.date_range("2000-01-31", periods=96, freq="ME")
        self.fold = synthetic_fold(self.month_ends, 6)
        self.levels = pd.Series(300.0 + 0.0 * np.arange(96), index=pd.PeriodIndex(self.month_ends, freq="M"))

    def growing_history(self, month_end):
        """A complete history for the origins this fold trains on."""
        months = pd.period_range("1988-01", month_end, freq="M")
        return pd.Series(100.0 + np.arange(len(months)), index=months, name=CPI)

    def labels(self, value=1.0):
        return np.full(len(self.month_ends), value, dtype=float)

    def known_at(self, year=1990):
        return np.array([pd.Timestamp(year=year, month=1, day=1)] * len(self.month_ends), dtype=object)

    def test_every_eligible_training_origin_is_a_row_in_fold_order(self):
        design = build_ar_design(
            fold_histories(self.fold, self.growing_history),
            fold=self.fold, horizon=6, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        self.assertEqual(design.positions, self.fold.train_positions)
        self.assertEqual(design.exclusions, ())
        self.assertEqual(design.matrix.shape, (len(self.fold.train_positions), 10))
        self.assertTrue(np.isfinite(design.matrix).all())

    def test_no_test_purge_or_embargo_position_enters_the_fit(self):
        design = build_ar_design(
            fold_histories(self.fold, self.growing_history),
            fold=self.fold, horizon=6, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        barred = set(self.fold.test_positions) | set(self.fold.purge_positions) | set(self.fold.embargo_positions)
        self.assertEqual(set(design.positions) & barred, set())
        self.assertEqual(max(design.positions), self.fold.train_positions[-1])

    def test_the_fold_object_is_not_touched(self):
        before = self.fold.identity
        design = build_ar_design(
            fold_histories(self.fold, self.growing_history),
            fold=self.fold, horizon=6, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        self.assertEqual(self.fold.identity, before)
        self.assertEqual(len(design.rows) + len(design.exclusions), len(self.fold.train_positions))

    def test_an_incomplete_history_excludes_that_origin_with_its_reason(self):
        histories = fold_histories(self.fold, self.growing_history)
        gap_position = self.fold.train_positions[10]
        gap_month = histories[gap_position].index[-6]          # inside that origin's own window
        histories[gap_position] = histories[gap_position].drop(gap_month)
        design = build_ar_design(
            histories, fold=self.fold, horizon=6, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        self.assertNotIn(gap_position, design.positions)
        self.assertEqual(design.exclusion_reasons(), {"incomplete_cpi_history": 1})
        self.assertIn(str(gap_month), design.exclusions[0].detail)
        self.assertEqual(design.exclusions[0].position, gap_position)

    def test_a_missing_history_for_one_origin_is_reported_not_silently_dropped(self):
        histories = fold_histories(self.fold, self.growing_history)
        dropped = self.fold.train_positions[3]
        histories.pop(dropped)
        design = build_ar_design(
            histories, fold=self.fold, horizon=6, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        self.assertEqual(design.exclusion_reasons(), {"no_history_for_origin": 1})
        self.assertEqual(design.exclusions[0].position, dropped)

    def test_a_label_that_is_not_finite_excludes_the_origin(self):
        labels = self.labels()
        labels[self.fold.train_positions[7]] = np.nan
        design = build_ar_design(
            fold_histories(self.fold, self.growing_history),
            fold=self.fold, horizon=6, labels=labels, label_known_at=self.known_at(),
            lag_months=1,
        )
        self.assertEqual(design.exclusion_reasons(), {"label_unavailable": 1})
        self.assertEqual(design.exclusions[0].position, self.fold.train_positions[7])

    def test_label_publication_at_fold_start_is_included(self):
        known = self.known_at()
        position = self.fold.train_positions[5]
        known[position] = self.fold.test_start
        design = build_ar_design(fold_histories(self.fold, self.growing_history), fold=self.fold,
                                 horizon=6, labels=self.labels(), label_known_at=known, lag_months=1)
        self.assertIn(position, design.positions)

    def test_missing_label_publication_is_excluded(self):
        known = self.known_at()
        position = self.fold.train_positions[5]
        known[position] = pd.NaT
        design = build_ar_design(fold_histories(self.fold, self.growing_history), fold=self.fold,
                                 horizon=6, labels=self.labels(), label_known_at=known, lag_months=1)
        self.assertNotIn(position, design.positions)
        self.assertEqual(design.exclusion_reasons(), {"label_unavailable": 1})

    def test_training_overlap_with_gap_is_refused(self):
        from copy import copy
        for field in ("purge_positions", "embargo_positions", "test_positions"):
            fold = copy(self.fold)
            object.__setattr__(fold, field, (self.fold.train_positions[0],) + getattr(self.fold, field))
            with self.subTest(field=field), self.assertRaises(ArSkipError):
                build_ar_design(fold_histories(self.fold, self.growing_history), fold=fold,
                                horizon=6, labels=self.labels(), label_known_at=self.known_at(), lag_months=1)

    def test_a_label_published_after_the_fold_starts_is_excluded(self):
        known = self.known_at()
        position = self.fold.train_positions[5]
        known[position] = self.fold.test_start + pd.Timedelta(days=1)
        design = build_ar_design(
            fold_histories(self.fold, self.growing_history),
            fold=self.fold, horizon=6, labels=self.labels(), label_known_at=known,
            lag_months=1,
        )
        self.assertEqual(design.exclusion_reasons(), {"label_published_after_fold_start": 1})
        self.assertEqual(design.exclusions[0].position, position)
        self.assertIn(str(self.fold.test_start.date()), design.exclusions[0].detail)

    def test_a_shorter_declared_purge_excludes_exactly_h_trailing_origins_once(self):
        # Hand-built fold: the declared purge is 2 months at h = 6, so the last
        # eligible origin is h months before train_end. That is one purge, not two.
        horizon = 6
        fold = synthetic_fold(self.month_ends, horizon, purge_months=2)
        self.assertEqual(last_label_eligible_origin(fold, horizon), fold.train_end + pd.offsets.MonthEnd(-horizon))
        design = build_ar_design(
            fold_histories(fold, self.growing_history),
            fold=fold, horizon=horizon, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        excluded = [exclusion for exclusion in design.exclusions
                    if exclusion.reason == "after_last_label_eligible_origin"]
        self.assertEqual(len(excluded), horizon)
        self.assertEqual([exclusion.position for exclusion in excluded],
                         list(fold.train_positions[-horizon:]))
        self.assertEqual(len(design.rows), len(fold.train_positions) - horizon)

    def test_each_row_is_built_from_its_own_origins_history(self):
        # The newest level of each origin's history encodes that origin's position,
        # so a row built from the wrong origin cannot match its own hand computation.
        def marker_history(month_end):
            months = pd.period_range("1988-01", month_end, freq="M")
            newest = pd.Period(month_end, freq="M")
            values = 100.0 + np.arange(len(months))
            values[months.get_loc(newest)] = 100.0 + 1000.0 * len(months) % 700.0
            return pd.Series(values, index=months, name=CPI)

        histories = fold_histories(self.fold, marker_history)
        design = build_ar_design(
            histories, fold=self.fold, horizon=6, labels=self.labels(), label_known_at=self.known_at(),
            lag_months=1,
        )
        for row in design.rows[:6]:
            with self.subTest(position=row.position):
                expected = build_ar_features(
                    histories[row.position], origin=self.fold.month_ends[row.position],
                    horizon=6, lag_months=1,
                )
                self.assertEqual(row.anchor, expected.anchor)
                np.testing.assert_array_equal(row.features, expected.values)

    def test_running_the_design_twice_is_deterministic(self):
        arguments = dict(fold=self.fold, horizon=6, labels=self.labels(),
                         label_known_at=self.known_at(), lag_months=1)
        histories = fold_histories(self.fold, self.growing_history)
        first = build_ar_design(histories, **arguments)
        second = build_ar_design(histories, **arguments)
        self.assertEqual(first.positions, second.positions)
        np.testing.assert_array_equal(first.matrix, second.matrix)

    def test_a_history_branch_that_carries_later_months_cannot_leak_them(self):
        # A single history object may span months after its origin; the row must
        # still stop at the lag cutoff.
        whole = pd.Series(
            100.0 + np.arange(200), index=pd.period_range("1990-01", periods=200, freq="M"), name=CPI,
        )
        origin = self.month_ends[40]
        row = build_ar_features(whole, origin=origin, horizon=6, lag_months=1)
        self.assertEqual(row.anchor, pd.Period(origin, freq="M") - 1)


class RealFoldTests(unittest.TestCase):
    """The real snapshot, the real folding geometry, and the preflight inventory."""

    def setUp(self):
        self.events = cpi_level_events()
        self.folds = real_folds()

    def test_the_rebuilt_folds_match_the_registered_geometry(self):
        for horizon, folds in self.folds.items():
            with self.subTest(horizon=horizon):
                self.assertEqual(len(folds), 26)
                self.assertEqual(len(folds[0].train_positions), FOLD0_LABEL_ELIGIBLE[horizon])
                self.assertEqual(folds[0].test_start, pd.Timestamp("2000-01-31"))
                self.assertEqual(folds[25].test_end, pd.Timestamp("2025-12-31"))
                self.assertEqual(len(folds[0].test_positions), 12)

    def test_early_folds_preserve_every_registered_training_origin(self):
        truth = self.events.sort_values("known_at").drop_duplicates("period_end").set_index("period_end")
        for horizon, folds in self.folds.items():
            for fold in folds[:2]:
                labels = np.full(len(MONTH_ENDS), np.nan)
                known = [pd.NaT] * len(MONTH_ENDS)
                for position in fold.train_positions:
                    base = truth.loc[fold.month_ends[position]]
                    future = truth.loc[fold.month_ends[position] + pd.offsets.MonthEnd(horizon)]
                    labels[position] = (1200 / horizon) * np.log(future.value / base.value)
                    known[position] = max(base.known_at, future.known_at)
                histories = {position: asof_history(self.events, fold.month_ends[position])
                             for position in fold.train_positions}
                design = build_ar_design(
                    histories, fold=fold, horizon=horizon,
                    labels=labels, label_known_at=known,
                    lag_months=1,
                )
                self.assertEqual(len(design.rows), FOLD0_LABEL_ELIGIBLE[horizon])
                self.assertEqual(design.exclusions, ())
                self.assertEqual(design.positions, fold.train_positions)
                self.assertTrue(all(known[position] <= fold.test_start for position in design.positions))

    def test_notebook_history_uses_the_verified_supplement_without_future_releases(self):
        import ast
        import json
        document = json.loads((ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb").read_text())
        namespace = {"pd": pd, "np": np}
        for cell in document["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code" and source.startswith("# 1.3.0-defs"):
                exec(source, namespace)
            if cell.get("id") == "t424a-defs":
                tree = ast.parse(source)
                selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                            and node.name == "t424a_cpi_history"]
                exec(compile(ast.Module(body=selected, type_ignores=[]), "notebook-history", "exec"), namespace)
        events = load_cpi_lookback(ROOT / "data/cpi-lookback.json")
        namespace.update(CPI_NODE=CPI, T424A_CPI_ONLY={CPI: events},
                         t311_first_vintages={CPI: pd.Timestamp("1949-03-24")},
                         t311_policies={CPI: {"native_cadence": "M", "mode": "passthrough",
                                             "cross_month_week": "not_applicable", "L_s": 1,
                                             "period_policy": "calendar_month"}})
        history, published = namespace["t424a_cpi_history"](pd.Timestamp("1990-01-31"))
        self.assertEqual(len(history.dropna()), 13)
        self.assertTrue((published <= pd.Timestamp("1990-01-31")).all())
        changed = events.copy()
        changed.loc[changed["period_end"] == pd.Timestamp("1989-12-31"), "known_at"] = pd.Timestamp("1990-02-01")
        late, _ = namespace["t424a_cpi_history"](pd.Timestamp("1990-01-31"), {CPI: changed})
        self.assertNotIn(pd.Period("1989-12", freq="M"), late.dropna().index)

    def test_first_origin_has_thirteen_published_levels(self):
        origin = pd.Timestamp("1990-01-31")
        history = asof_history(self.events, origin)
        for horizon in AR_HORIZONS:
            vector = build_ar_features(history, origin=origin, horizon=horizon, lag_months=1)
            self.assertEqual(vector.anchor, pd.Period("1989-12", freq="M"))
            self.assertEqual(vector.months[0], pd.Period("1988-12", freq="M"))

    def test_development_windows_keep_their_early_history(self):
        # Development training windows of 60–84 months start on the same grid.
        for length in (60, 72, 84):
            for horizon in AR_HORIZONS:
                for origin in MONTH_ENDS[:length]:
                    build_ar_features(asof_history(self.events, origin), origin=origin,
                                      horizon=horizon, lag_months=1)

    def test_lookback_source_receipts_and_release_boundary(self):
        verify_cpi_lookback_source(ROOT / "data/cpi-lookback.json")
        events = load_cpi_lookback(ROOT / "data/cpi-lookback.json")
        self.assertEqual(len(events), 13)
        before = asof_history(self.events, pd.Timestamp("1990-01-18"))
        at = asof_history(self.events, pd.Timestamp("1990-01-19"))
        self.assertNotIn(pd.Period("1989-12", freq="M"), before.index)
        self.assertEqual(at.loc[pd.Period("1989-12", freq="M")], 126.1)

    def test_lookback_tampering_is_refused(self):
        import json
        import tempfile
        source = ROOT / "data/cpi-lookback.json"
        for target in ("events", "receipts"):
            document = json.loads(source.read_text())
            document[target] = []
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "lookback.json"
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    load_cpi_lookback(path)

    def test_every_test_origin_of_fold_zero_has_complete_history(self):
        fold = self.folds[6][0]
        entries = [
            ArOrigin(position=position, origin=fold.month_ends[position],
                     history=asof_history(self.events, fold.month_ends[position]))
            for position in fold.test_positions
        ]
        matrix = build_ar_matrix(entries, horizon=6, lag_months=1)
        self.assertEqual(matrix.values.shape, (12, 10))
        self.assertEqual(matrix.positions, fold.test_positions)
        self.assertTrue(np.isfinite(matrix.values).all())

    def test_the_december_2025_test_origin_is_refused_and_the_other_eleven_stand(self):
        # October 2025 is a permanent gap, so the last fold's last test origin cannot be
        # forecast. It must be refused loudly, and the other eleven origins of that fold
        # must still be usable, because the exclusion is shared by every model.
        fold = self.folds[6][25]
        self.assertEqual(fold.test_end, pd.Timestamp("2025-12-31"))
        last = fold.test_positions[-1]
        self.assertEqual(fold.month_ends[last], pd.Timestamp("2025-12-31"))
        entries = [
            ArOrigin(position=position, origin=fold.month_ends[position],
                     history=asof_history(self.events, fold.month_ends[position]))
            for position in fold.test_positions
        ]
        with self.assertRaises(ArSkipError) as caught:
            build_ar_matrix(entries, horizon=6, lag_months=1)
        self.assertIn("2025-10", str(caught.exception))
        self.assertIn("2025-12-31", str(caught.exception))

        without_last = build_ar_matrix(entries[:-1], horizon=6, lag_months=1)
        self.assertEqual(without_last.values.shape, (11, 10))
        self.assertEqual(without_last.positions, fold.test_positions[:-1])
        # The 2025-11 origin's nominal cutoff month is the missing October, so its
        # anchor legitimately falls back to 2025-09 and its window is complete.
        self.assertEqual(without_last.anchors[-1], pd.Period("2025-09", freq="M"))


class OlsInitialisationTests(unittest.TestCase):
    """The OLS initialisation runs in float64 and lands in the trainable head."""

    def design(self, matrix, labels, *, horizon=6):
        names = ar_skip.ar_feature_names(horizon)
        rows = tuple(
            ar_skip.ArDesignRow(
                position=index,
                origin=pd.Timestamp("2000-01-31") + pd.offsets.MonthEnd(index),
                anchor=pd.Period("2000-01", freq="M") + index,
                features=np.asarray(matrix[index], dtype=float),
                label=float(labels[index]),
            )
            for index in range(len(labels))
        )
        return ar_skip.ArDesign(horizon=horizon, names=names, rows=rows, exclusions=())

    def test_exact_linear_data_is_recovered_and_the_head_matches_it(self):
        horizon = 6
        generator = np.random.default_rng(0)
        columns = len(ar_skip.ar_feature_names(horizon))
        matrix = generator.normal(size=(200, columns))
        coefficients = np.linspace(-0.5, 0.5, columns)
        intercept = 1.75
        labels = intercept + matrix @ coefficients
        design = self.design(matrix, labels, horizon=horizon)
        head, report = fit_ar_head(design, target_mean=0.0)

        augmented = np.column_stack([np.ones(matrix.shape[0]), matrix])
        expected, *_rest = np.linalg.lstsq(augmented, labels, rcond=None)
        np.testing.assert_allclose(
            head.linear.weight.detach().numpy()[0], expected[1:], rtol=1e-5, atol=1e-5,
        )
        self.assertAlmostEqual(float(head.linear.bias.detach()), float(expected[0]), places=5)
        predictions = head(torch.from_numpy(matrix).to(torch.float32)).detach().numpy()
        np.testing.assert_allclose(predictions, labels, rtol=1e-4, atol=1e-3)
        self.assertEqual(report.n_rows, 200)
        self.assertEqual(report.n_parameters, columns + 1)
        self.assertEqual(report.rank, columns + 1)
        self.assertFalse(report.rank_deficient)
        self.assertAlmostEqual(report.intercept, float(expected[0]), places=9)
        self.assertLess(report.residual_sum_of_squares, 1e-12)

    def test_the_intercept_is_the_bias_and_never_an_input_column(self):
        horizon = 1
        columns = len(ar_skip.ar_feature_names(horizon))
        matrix = np.zeros((4, columns))
        labels = np.array([2.5, 2.5, 2.5, 2.5])
        head, report = fit_ar_head(self.design(matrix, labels, horizon=horizon), target_mean=0.0)
        self.assertAlmostEqual(float(head.linear.bias.detach()), 2.5, places=6)
        np.testing.assert_allclose(head.linear.weight.detach().numpy(), 0.0, atol=1e-6)
        self.assertNotIn("intercept", head.names)
        self.assertNotIn("const", [name.lower() for name in head.names])
        self.assertEqual(report.coefficients, tuple([0.0] * columns))

    def test_a_rank_deficient_design_takes_the_minimum_norm_solution(self):
        horizon = 1
        columns = len(ar_skip.ar_feature_names(horizon))
        base = np.random.default_rng(1).normal(size=(50, 1))
        matrix = np.zeros((50, columns))
        matrix[:, 0] = base[:, 0]
        matrix[:, 1] = 2.0 * base[:, 0]          # exactly collinear with column 0
        labels = 3.0 + 1.5 * base[:, 0]
        head, report = fit_ar_head(self.design(matrix, labels, horizon=horizon), target_mean=0.0)
        self.assertTrue(report.rank_deficient)
        self.assertEqual(report.rank, 2, "the intercept plus one independent direction")
        self.assertIn("rank deficient", report.summary())
        weights = head.linear.weight.detach().numpy()[0]
        np.testing.assert_allclose(float(weights[:2] @ np.array([1.0, 2.0])), 1.5, rtol=1e-5, atol=1e-5)
        self.assertAlmostEqual(float(head.linear.bias.detach()), 3.0, places=5)
        self.assertAlmostEqual(float(weights[1]) / weights[0], 2.0, places=3)
        np.testing.assert_allclose(weights[2:], 0.0, atol=1e-8)

    def test_an_empty_or_invalid_design_raises(self):
        horizon = 6
        empty = ar_skip.ArDesign(horizon=horizon, names=ar_skip.ar_feature_names(horizon),
                                 rows=(), exclusions=())
        with self.assertRaises(ArSkipError):
            fit_ar_head(empty, target_mean=0.0)
        matrix = np.zeros((3, len(ar_skip.ar_feature_names(horizon))))
        bad_features = matrix.copy()
        bad_features[0, 0] = np.inf
        with self.assertRaises(ArSkipError):
            fit_ar_head(self.design(bad_features, np.ones(3), horizon=horizon), target_mean=0.0)
        with self.assertRaises(ArSkipError):
            fit_ar_head(self.design(matrix, np.array([1.0, np.nan, 1.0]), horizon=horizon), target_mean=0.0)

    def test_a_design_wrongly_labelled_with_another_horizons_columns_raises(self):
        horizon = 6
        matrix = np.zeros((3, 10))
        design = self.design(matrix, np.ones(3), horizon=horizon)
        wrong = ar_skip.ArDesign(horizon=horizon, names=("d0",) * 10, rows=design.rows,
                                 exclusions=())
        with self.assertRaises(ArSkipError):
            fit_ar_head(wrong, target_mean=0.0)


class TrainabilityTests(unittest.TestCase):
    """The copied AR parameters stay trainable, and a new fold starts clean."""

    def design(self, horizon, offset=0.0, rows=40):
        columns = len(ar_skip.ar_feature_names(horizon))
        generator = np.random.default_rng(7)
        matrix = generator.normal(size=(rows, columns))
        labels = offset + 0.3 * matrix[:, 0] - 0.2 * matrix[:, 1] + 0.5
        entries = tuple(
            ar_skip.ArDesignRow(
                position=index,
                origin=pd.Timestamp("2000-01-31") + pd.offsets.MonthEnd(index),
                anchor=pd.Period("2000-01", freq="M") + index,
                features=matrix[index],
                label=float(labels[index]),
            )
            for index in range(rows)
        )
        return ar_skip.ArDesign(horizon=horizon, names=ar_skip.ar_feature_names(horizon),
                                rows=entries, exclusions=())

    def test_parameters_are_trainable_and_receive_finite_gradients(self):
        head, _ = fit_ar_head(self.design(6), target_mean=0.0)
        self.assertTrue(head.linear.weight.requires_grad)
        self.assertTrue(head.linear.bias.requires_grad)
        features = torch.randn(8, len(head.names))
        loss = head(features).pow(2).mean()
        loss.backward()
        for name, parameter in head.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_an_optimiser_step_moves_the_ar_coefficients(self):
        head, _ = fit_ar_head(self.design(6), target_mean=0.0)
        before = head.linear.weight.detach().clone()
        optimiser = torch.optim.SGD(head.parameters(), lr=0.5)
        optimiser.zero_grad()
        head(torch.randn(16, len(head.names))).pow(2).mean().backward()
        optimiser.step()
        self.assertFalse(torch.allclose(before, head.linear.weight.detach()))

    def test_a_new_head_never_inherits_the_previous_folds_coefficients(self):
        first, first_report = fit_ar_head(self.design(6, offset=0.0), target_mean=0.0)
        second, second_report = fit_ar_head(self.design(6, offset=50.0), target_mean=0.0)
        self.assertNotEqual(first_report.coefficients, second_report.coefficients)
        self.assertNotAlmostEqual(float(first.linear.bias.detach()), float(second.linear.bias.detach()),
                                  places=3)
        self.assertAlmostEqual(float(second.linear.bias.detach()), 50.5, places=4)
        # The first head is untouched by the second fit.
        np.testing.assert_allclose(
            first.linear.weight.detach().numpy()[0], first_report.coefficients, rtol=1e-5, atol=1e-6,
        )

    def test_an_unfit_head_predicts_zero_and_reports_nothing(self):
        head = ArHead(6)
        features = torch.randn(3, len(head.names))
        torch.testing.assert_close(head(features), torch.zeros(3))
        with self.assertRaises(ArSkipError):
            head(torch.randn(3, 9))

    def test_a_narrow_float_dtype_is_used_for_the_batch_and_the_parameters(self):
        head, _ = fit_ar_head(self.design(6), target_mean=0.0)
        head = head.to(torch.float64)
        out = head(torch.randn(4, len(head.names), dtype=torch.float64))
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(head.weight.dtype, torch.float64)


class SkipAndCompositionTests(unittest.TestCase):
    """The skip concatenation, and the additive composition of the two paths."""

    def setUp(self):
        self.nodes = tuple(["CPIAUCNS"] + [f"predictor_{index}" for index in range(1, 6)])

    def test_the_widths_and_ordering_of_the_skip(self):
        for hidden in (16, 32):
            with self.subTest(hidden=hidden):
                h0 = torch.randn(4, 7, len(self.nodes), hidden)
                h2 = torch.randn(4, 7, len(self.nodes), hidden)
                both = skip_features(h0, h2, node_ids=self.nodes)
                self.assertEqual(tuple(both.shape), (4, 7, 2 * hidden))
                torch.testing.assert_close(both[..., :hidden], h0[..., 0, :])
                torch.testing.assert_close(both[..., hidden:], h2[..., 0, :])
                origin = skip_features(h0, h2, node_ids=self.nodes, origin=3)
                self.assertEqual(tuple(origin.shape), (4, 2 * hidden))
                torch.testing.assert_close(origin, both[:, 3, :])

    def test_a_batch_of_one_works(self):
        h0 = torch.randn(1, 5, len(self.nodes), 16)
        h2 = torch.randn(1, 5, len(self.nodes), 16)
        self.assertEqual(tuple(skip_features(h0, h2, node_ids=self.nodes).shape), (1, 5, 32))

    def test_the_cpi_position_comes_from_the_node_order_not_from_position_zero(self):
        nodes = tuple(["predictor_a", "CPIAUCNS", "predictor_b"])
        self.assertEqual(cpi_position(nodes), 1)
        h0 = torch.randn(2, 3, 3, 4)
        h2 = torch.randn(2, 3, 3, 4)
        both = skip_features(h0, h2, node_ids=nodes)
        torch.testing.assert_close(both[..., :4], h0[..., 1, :])
        with self.assertRaises(ArSkipError):
            cpi_position(("predictor_a", "predictor_b"))
        with self.assertRaises(ArSkipError):
            cpi_position(("predictor_a", "predictor_a"))

    def test_mismatched_or_invalid_shapes_are_refused(self):
        good = torch.randn(2, 4, len(self.nodes), 8)
        cases = {
            "different shapes": (good, torch.randn(2, 4, len(self.nodes), 9)),
            "wrong rank": (good, torch.randn(2, 4, len(self.nodes))),
            "wrong node count": (good, torch.randn(2, 4, len(self.nodes) + 1, 8)),
            "origin outside the window": (good, good),
        }
        for label, (h0, h2) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ArSkipError):
                    if label == "origin outside the window":
                        skip_features(h0, h2, node_ids=self.nodes, origin=4)
                    else:
                        skip_features(h0, h2, node_ids=self.nodes)
        with self.assertRaises(ArSkipError):
            skip_features(good.to(torch.float64), good, node_ids=self.nodes)

    def test_gradients_reach_both_encoder_paths_through_the_skip(self):
        h0 = torch.randn(3, 5, len(self.nodes), 8, requires_grad=True)
        h2 = torch.randn(3, 5, len(self.nodes), 8, requires_grad=True)
        skip_features(h0, h2, node_ids=self.nodes, origin=4).pow(2).sum().backward()
        for name, tensor in (("h0", h0), ("h2", h2)):
            with self.subTest(path=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(bool(torch.isfinite(tensor.grad).all()))
                self.assertGreater(float(tensor.grad.abs().sum()), 0.0)
        others = torch.cat([h0.grad[..., 1:, :], h2.grad[..., 1:, :]])
        torch.testing.assert_close(others, torch.zeros_like(others))

    def test_zeroing_h2_leaves_the_h0_skip_intact(self):
        h0 = torch.randn(2, 6, len(self.nodes), 16)
        zeros = torch.zeros_like(h0)
        both = skip_features(h0, zeros, node_ids=self.nodes)
        torch.testing.assert_close(both[..., :16], h0[..., 0, :])
        torch.testing.assert_close(both[..., 16:], torch.zeros(2, 6, 16))

    def test_the_head_and_the_skip_can_be_composed_and_the_skip_never_detaches_h0(self):
        head, _ = fit_ar_head(OlSDesignFactory.linear(6), target_mean=0.0)
        h0 = torch.randn(2, 5, len(self.nodes), 8, requires_grad=True)
        h2 = torch.randn(2, 5, len(self.nodes), 8, requires_grad=True)
        skip = skip_features(h0, h2, node_ids=self.nodes, origin=4)
        self.assertTrue(skip.requires_grad)
        self.assertEqual(tuple(skip.shape), (2, 16))
        self.assertEqual(head.names, ar_skip.ar_feature_names(6))

    def test_a_zero_residual_reproduces_the_ar_prediction(self):
        head, _ = fit_ar_head(OlSDesignFactory.linear(6), target_mean=0.0)
        features = torch.randn(5, len(head.names))
        ar = head(features)
        zeros = torch.zeros_like(ar)
        torch.testing.assert_close(compose_prediction(zeros, ar), ar)

    def test_composition_refuses_broadcast_prone_shapes(self):
        ar = torch.randn(4)
        cases = {
            "[B] + [B, 1]": torch.zeros(4, 1),
            "[B, 1] + [B]": None,
            "[1] + [B]": torch.zeros(1),
            "scalar + [B]": torch.zeros(()),
        }
        for label, residual in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ArSkipError):
                    if residual is None:
                        compose_prediction(torch.zeros(4, 1), ar)
                    else:
                        compose_prediction(residual, ar)
        with self.assertRaises(ArSkipError):
            compose_prediction(torch.zeros(4), torch.zeros(4, dtype=torch.float64))

    def test_composition_carries_gradients_to_both_paths(self):
        ar = torch.randn(3, requires_grad=True)
        residual = torch.randn(3, requires_grad=True)
        compose_prediction(residual, ar).sum().backward()
        torch.testing.assert_close(ar.grad, torch.ones(3))
        torch.testing.assert_close(residual.grad, torch.ones(3))

    def test_the_composition_matches_an_explicit_helper_free_calculation(self):
        head, report = fit_ar_head(OlSDesignFactory.linear(1, rows=60), target_mean=0.0)
        features = np.random.default_rng(3).normal(size=(9, len(head.names)))
        ar = head(torch.from_numpy(features).to(torch.float32)).detach().numpy()
        expected = (np.asarray(report.coefficients) @ features.T
                    + report.intercept).astype(np.float32)
        np.testing.assert_allclose(ar, expected, rtol=1e-5, atol=1e-4)


class OlSDesignFactory:
    """Small deterministic designs shared by the head, skip and group tests."""

    @staticmethod
    def linear(horizon, offset=0.0, rows=48, seed=11):
        columns = len(ar_skip.ar_feature_names(horizon))
        matrix = np.random.default_rng(seed).normal(size=(rows, columns))
        labels = offset + 0.4 * matrix[:, 0] - 0.15 * matrix[:, 2] + 0.8
        entries = tuple(
            ar_skip.ArDesignRow(
                position=index,
                origin=pd.Timestamp("2000-01-31") + pd.offsets.MonthEnd(index),
                anchor=pd.Period("2000-01", freq="M") + index,
                features=matrix[index],
                label=float(labels[index]),
            )
            for index in range(rows)
        )
        return ar_skip.ArDesign(horizon=horizon, names=ar_skip.ar_feature_names(horizon),
                                rows=entries, exclusions=())


class ParameterGroupTests(unittest.TestCase):
    def test_registered_defaults_and_head_membership(self):
        head = ar_skip.ArHead(6)
        groups = ar_parameter_groups(head, residual_weight_decay=0.4, lr=0.002)
        by_name = {group.name: group for group in groups}
        self.assertEqual(AR_WEIGHT_DECAY_SCALE, 0.1)
        self.assertAlmostEqual(by_name["ar_weight"].weight_decay, 0.04)
        self.assertEqual(by_name["ar_weight"].parameters, (head.weight,))
        self.assertEqual(by_name["ar_bias"].parameters, (head.bias,))
        self.assertEqual(by_name["ar_weight"].lr, 0.0002)
        self.assertEqual(by_name["ar_bias"].lr, 0.0002)

    def test_a_head_registered_on_the_residual_model_is_grouped_once(self):
        head = ar_skip.ArHead(6)
        residual = torch.nn.Module()
        residual.add_module("ar", head)
        groups = ar_parameter_groups(head, residual, residual_weight_decay=0.4)
        ids = [id(parameter) for group in groups for parameter in group.parameters]
        self.assertCountEqual(ids, [id(head.weight), id(head.bias)])
        by_name = {group.name: group for group in groups}
        self.assertEqual(by_name["residual_weight"].parameters, ())
        self.assertEqual(by_name["residual_bias"].parameters, ())

    def test_shared_groups_keep_every_bias_unpenalized_and_head_rates_lower(self):
        head = ar_skip.ArHead(6)
        residual = torch.nn.Linear(3, 2)
        groups = ar_parameter_groups(head, residual, residual_weight_decay=0.4, ar_decay_scale=0.25)
        by_name = {group.name: group for group in groups}
        self.assertEqual(by_name["ar_weight"].weight_decay, 0.1)
        self.assertEqual(by_name["residual_weight"].weight_decay, 0.4)
        self.assertEqual(by_name["ar_bias"].weight_decay, 0)
        self.assertEqual(by_name["residual_bias"].weight_decay, 0)
        self.assertLess(by_name["ar_weight"].lr, by_name["residual_weight"].lr)
        ids = [id(p) for group in groups for p in group.parameters]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for m in (head, residual) for p in m.parameters()})
        optimizer = torch.optim.AdamW([group.as_kwargs() for group in groups])
        self.assertEqual(len(optimizer.param_groups), 4)

    def test_invalid_decay_scales_and_frozen_parameters_are_refused(self):
        head = ar_skip.ArHead(6)
        for scale in (-1, 1, 5, float("nan"), float("inf"), True):
            with self.subTest(scale=scale), self.assertRaises(ArSkipError):
                ar_parameter_groups(head, residual_weight_decay=0.1, ar_decay_scale=scale)
        for decay in (-1, 0, float("nan"), float("inf")):
            with self.subTest(decay=decay), self.assertRaises(ArSkipError):
                ar_parameter_groups(head, residual_weight_decay=decay)
        head.weight.requires_grad_(False)
        with self.assertRaises(ArSkipError):
            ar_parameter_groups(head, residual_weight_decay=0.1)


class IntegratedHeadTests(unittest.TestCase):
    def test_actual_stgnn_matches_raw_ols_with_training_mean_exactly_once(self):
        from abacus_core.model.decoder import MLPDecoder, STGNN
        from abacus_core.model.loss import fit_target_scale
        design = OlSDesignFactory.linear(1, offset=3.0, rows=24)
        scale = fit_target_scale(torch.tensor(design.labels, dtype=torch.float32), list(range(24)))
        head, report = fit_ar_head(design, target_mean=float(scale.mean[0]))
        model = STGNN(CausalTCN(6, horizon=1, hidden=4), RGATStack(4),
                      MLPDecoder(4), (0,), scale)
        x = torch.randn(24, 8, 1, 6)
        x[..., OBSERVED] = 1
        out = model(x, torch.zeros(2, 0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64),
                    linear_terms=head(torch.tensor(design.matrix, dtype=torch.float32)))
        augmented = np.column_stack([np.ones(24), design.matrix])
        expected = augmented @ np.linalg.lstsq(augmented, design.labels, rcond=None)[0]
        torch.testing.assert_close(out.pred[:, 0], torch.tensor(expected, dtype=torch.float32))
        self.assertLess(abs(report.intercept), 1.0)
        out.pred.sum().backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertIsNotNone(head.bias.grad)

    def test_head_refuses_mismatched_float_dtype(self):
        head = ar_skip.ArHead(1)
        with self.assertRaises(ArSkipError):
            head(torch.zeros(2, len(head.names), dtype=torch.float64))
        for mean in (float("nan"), float("inf")):
            with self.assertRaises(ArSkipError):
                fit_ar_head(OlSDesignFactory.linear(1), target_mean=mean)

    def test_full_sequence_skip_retains_both_gradients(self):
        h0 = torch.randn(2, 3, 2, 4, requires_grad=True)
        h2 = torch.randn(2, 3, 2, 4, requires_grad=True)
        skip_features(h0, h2, node_ids=("other", CPI)).sum().backward()
        for tensor in (h0, h2):
            self.assertIsNotNone(tensor.grad)
            torch.testing.assert_close(tensor.grad[:, :, 1], torch.ones_like(tensor.grad[:, :, 1]))
            torch.testing.assert_close(tensor.grad[:, :, 0], torch.zeros_like(tensor.grad[:, :, 0]))


class ExistingBehaviourTests(unittest.TestCase):
    """The interfaces this task must not disturb."""

    def test_the_multi_target_label_interface_is_unchanged(self):
        months = pd.period_range("2000-01", periods=40, freq="M")
        nodes = ["CPIAUCNS", "predictor"]
        frame = pd.DataFrame(100.0 + np.arange(len(months))[:, None] * np.ones((1, 2)),
                             index=months, columns=nodes)
        scaler = fit_node_scaler(frame, nodes, list(range(len(months))))
        panel = build_panel_tensor(frame, nodes, frozenset({nodes[0]}), scaler)
        targets = torch.randn(len(months), 3)
        targets[5, 2] = float("nan")
        dataset = WindowDataset([(panel, 30)], targets, 5)
        batch = next(iter(DataLoader(dataset, batch_size=1)))
        self.assertEqual(tuple(batch.y.shape), (1, 3))
        self.assertEqual(tuple(batch.y_mask.shape), (1, 3))
        self.assertEqual(len(FEATURE_NAMES), 6)

    def test_the_encoder_and_graph_still_satisfy_the_causality_invariant(self):
        torch.manual_seed(0)
        nodes = 4
        time_steps = 6
        edges = torch.tensor([[0, 1, 2, 3], [3, 3, 1, 0]], dtype=torch.int64)
        edge_type = torch.zeros(edges.shape[1], dtype=torch.int64)
        encoder = CausalTCN(in_features=len(FEATURE_NAMES), horizon=6)
        rgat = RGATStack(hidden=16)

        class Composed(torch.nn.Module):
            def forward(self, x):
                present = node_present_by_step(x[..., OBSERVED])
                return rgat(encoder(x), edges, edge_type, present).h

        x = torch.randn(2, time_steps, nodes, len(FEATURE_NAMES))
        x[..., OBSERVED] = 1.0
        assert_no_future_dependence(Composed(), x)
        self.assertEqual(len(rgat.layers), 2)


if __name__ == "__main__":
    unittest.main()
