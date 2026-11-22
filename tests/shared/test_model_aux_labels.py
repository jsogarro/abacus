"""Task 6a.1.1 (spec D.1): the approved auxiliary labels and their masks.

Every expected value is written from D.1's definition — ``(r[t+h] - r[t]) / h``
for a non-CPI node and the frozen ``1200``-scaled annualised change for CPI —
and from hand arithmetic on a two-node table, not from the module under test.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from abacus_core.model.aux_labels import (
    ANNUALISED_TARGET_SCALE,
    AuxiliaryLabelError,
    AuxLevels,
    build_auxiliary_labels,
    first_release_levels,
)

MONTHS = pd.period_range("2000-01", periods=12, freq="M")


def levels_table(cpi=None, pay=None) -> pd.DataFrame:
    """Two nodes on a monthly grid: a log-class CPI and a raw rate index."""
    cpi_values = np.arange(12, dtype=float) * 0.01 if cpi is None else np.asarray(cpi, float)
    pay_values = 100.0 + np.arange(12, dtype=float) if pay is None else np.asarray(pay, float)
    return pd.DataFrame({"CPIAUCNS": cpi_values, "PAYNSA": pay_values}, index=MONTHS)


def published(months=MONTHS) -> pd.DataFrame:
    """Every node published on the first of the month after its reference month."""
    stamp = [pd.Timestamp(month.end_time) for month in months]
    return pd.DataFrame(
        {
            "CPIAUCNS": stamp,
            "PAYNSA": stamp,
        },
        index=months,
    )


class HandComputationTests(unittest.TestCase):
    def test_auxiliary_change_is_the_horizon_average_of_the_level_representation(self):
        table = levels_table()
        labels = build_auxiliary_labels(
            table, horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        # r = 100, 101, 102, 103, ... so (r[3] - r[0]) / 3 is exactly 1.0.
        self.assertAlmostEqual(float(labels.labels[0, 1]), (103.0 - 100.0) / 3.0, places=6)
        self.assertAlmostEqual(float(labels.labels[2, 1]), (105.0 - 102.0) / 3.0, places=6)

    def test_cpi_column_keeps_the_frozen_1200_scaled_target(self):
        table = levels_table()
        labels = build_auxiliary_labels(
            table, horizon=6, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        # The CPI representation is already a log, so the label is 1200 * (r[6] - r[0]) / 6.
        expected = ANNUALISED_TARGET_SCALE * (0.06 - 0.00) / 6.0
        self.assertAlmostEqual(float(labels.labels[0, 0]), expected, places=5)
        self.assertAlmostEqual(ANNUALISED_TARGET_SCALE, 1200.0)

    def test_the_same_change_scales_by_1200_on_the_cpi_column_only(self):
        identical = pd.DataFrame(
            {"CPIAUCNS": np.arange(12, dtype=float) * 0.01,
             "PAYNSA": np.arange(12, dtype=float) * 0.01},
            index=MONTHS,
        )
        labels = build_auxiliary_labels(
            identical, horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        torch.testing.assert_close(
            labels.labels[:9, 0], labels.labels[:9, 1] * ANNUALISED_TARGET_SCALE,
            rtol=1e-6, atol=1e-5,
        )

    def test_the_two_columns_use_different_scales_on_the_same_change(self):
        table = pd.DataFrame(
            {"CPIAUCNS": np.full(12, 0.02), "PAYNSA": np.full(12, 7.0)}, index=MONTHS
        )
        table.loc[MONTHS[3]:, "CPIAUCNS"] = 0.05
        table.loc[MONTHS[3]:, "PAYNSA"] = 10.0
        labels = build_auxiliary_labels(
            table, horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        self.assertAlmostEqual(float(labels.labels[0, 0]), 1200.0 * (0.05 - 0.02) / 3.0, places=4)
        self.assertAlmostEqual(float(labels.labels[0, 1]), (10.0 - 7.0) / 3.0, places=6)


class EndpointMaskTests(unittest.TestCase):
    def test_endpoint_beyond_the_label_bound_is_dropped(self):
        labels = build_auxiliary_labels(
            levels_table(),
            horizon=3,
            target_node="CPIAUCNS",
            auxiliary_nodes=("PAYNSA",),
            label_bound="2000-06",
        )
        # Origin 2000-03 has endpoint 2000-06, which is the bound: kept.
        self.assertTrue(bool(labels.endpoint_mask[2].all()))
        # Origin 2000-04 has endpoint 2000-07: beyond the bound, so dropped.
        self.assertFalse(bool(labels.endpoint_mask[3].any()))
        self.assertTrue(bool(torch.isnan(labels.labels[3]).all()))

    def test_endpoint_past_the_grid_is_dropped(self):
        labels = build_auxiliary_labels(
            levels_table(), horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        # Twelve months and h = 3 give nine complete labels, the last at position 8.
        self.assertEqual(int(labels.endpoint_mask[:, 0].sum()), 9)
        self.assertFalse(bool(labels.endpoint_mask[9:].any()))
        self.assertTrue(bool(torch.isnan(labels.labels[9:]).all()))

    def test_a_missing_origin_level_is_node_absence_not_a_zero(self):
        table = levels_table()
        table.loc[MONTHS[2], "PAYNSA"] = np.nan
        labels = build_auxiliary_labels(
            table, horizon=1, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        self.assertFalse(bool(labels.presence_mask[2, 1]))
        self.assertTrue(bool(torch.isnan(labels.labels[2, 1])))
        self.assertFalse(bool(labels.fit_mask[2, 1]))
        # CPI is untouched at the same origin.
        self.assertTrue(bool(labels.fit_mask[2, 0]))

    def test_a_missing_endpoint_level_drops_the_label(self):
        table = levels_table()
        table.loc[MONTHS[5], "PAYNSA"] = np.nan
        labels = build_auxiliary_labels(
            table, horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        # Origin 2 has endpoint 5: unavailable. Origin 3 has endpoint 6: fine.
        self.assertFalse(bool(labels.endpoint_mask[2, 1]))
        self.assertTrue(bool(labels.endpoint_mask[3, 1]))


class PublicationTests(unittest.TestCase):
    def test_an_endpoint_published_after_the_information_set_is_masked(self):
        dates = published()
        dates.loc[MONTHS[4]:, "PAYNSA"] = pd.Timestamp("2010-01-31")
        labels = build_auxiliary_labels(
            levels_table(),
            horizon=3,
            target_node="CPIAUCNS",
            auxiliary_nodes=("PAYNSA",),
            endpoint_known_at=dates,
            label_known_by="2005-01-31",
        )
        # Origin 1 needs the level at 2000-05, published in 2010: not eligible.
        self.assertFalse(bool(labels.publication_mask[1, 1]))
        self.assertFalse(bool(labels.fit_mask[1, 1]))
        self.assertTrue(bool(torch.isnan(labels.labels[1, 1])))
        # Origin 0 needs 2000-01 and 2000-04, both published inside the set.
        self.assertTrue(bool(labels.fit_mask[0, 1]))

    def test_a_missing_publication_date_fails_closed(self):
        dates = published()
        dates.loc[MONTHS[2], "PAYNSA"] = pd.NaT
        labels = build_auxiliary_labels(
            levels_table(),
            horizon=1,
            target_node="CPIAUCNS",
            auxiliary_nodes=("PAYNSA",),
            endpoint_known_at=dates,
            label_known_by="2005-01-31",
        )
        self.assertFalse(bool(labels.publication_mask[2, 1]))
        self.assertFalse(bool(labels.fit_mask[2, 1]))

    def test_dates_without_an_information_set_are_refused(self):
        with self.assertRaises(AuxiliaryLabelError):
            build_auxiliary_labels(
                levels_table(),
                horizon=3,
                target_node="CPIAUCNS",
                auxiliary_nodes=("PAYNSA",),
                endpoint_known_at=published(),
            )
        with self.assertRaises(AuxiliaryLabelError):
            build_auxiliary_labels(
                levels_table(),
                horizon=3,
                target_node="CPIAUCNS",
                auxiliary_nodes=("PAYNSA",),
                label_known_by="2005-01-31",
            )


class ProxyTests(unittest.TestCase):
    """DU-001: the oldest vintage, only while the origin precedes the first vintage."""

    FIRST_VINTAGE = pd.Timestamp("2000-07-31")

    def unpublished_dates(self) -> pd.DataFrame:
        """Neither node is published inside the 2005 information set used below."""
        dates = published()
        dates["PAYNSA"] = pd.Timestamp("2010-01-31")
        dates["CPIAUCNS"] = pd.Timestamp("2010-01-31")
        return dates

    def build(self, **changes: object):
        arguments: dict[str, object] = {
            "horizon": 1,
            "target_node": "CPIAUCNS",
            "auxiliary_nodes": ("PAYNSA",),
            "endpoint_known_at": self.unpublished_dates(),
            "label_known_by": "2005-01-31",
            "proxy_nodes": ("PAYNSA",),
            "proxy_first_vintage": {"PAYNSA": self.FIRST_VINTAGE},
            "proxy_oldest_levels": levels_table(),
        }
        arguments.update(changes)
        return build_auxiliary_labels(levels_table(), **arguments)  # type: ignore[arg-type]

    def test_a_series_is_proxied_before_its_first_vintage_and_not_after(self):
        labels = self.build()
        # 2000-01 .. 2000-06 precede the 2000-07-31 vintage; 2000-07 onward does not.
        self.assertTrue(bool(labels.proxy_mask[:6, 1].all()))
        self.assertFalse(bool(labels.proxy_mask[6:, 1].any()))
        self.assertFalse(bool(labels.proxy_mask[:, 0].any()))
        # The proxy — not a publication claim — is what admits the early rows.
        self.assertFalse(bool(labels.publication_mask[0, 1]))
        self.assertTrue(bool(labels.fit_mask[0, 1]))
        self.assertTrue(bool(torch.isfinite(labels.labels[0, 1])))

    def test_a_proxy_is_not_admitted_after_the_label_cutoff(self):
        """A first vintage later than ``label_known_by`` must not widen the information set."""
        labels = self.build(
            label_known_by="2000-07-01",
            proxy_first_vintage={"PAYNSA": pd.Timestamp("2000-10-31")},
        )
        # 2000-01 .. 2000-06 end on or before the cutoff; 2000-07 .. 2000-09 precede the
        # vintage but were not yet known, so the proxy must not admit them.
        self.assertTrue(bool(labels.proxy_mask[:6, 1].all()))
        self.assertFalse(bool(labels.proxy_mask[6:, 1].any()))
        self.assertFalse(bool(labels.endpoint_proxy_mask[5:, 1].any()))
        self.assertFalse(bool(labels.fit_mask[5:, 1].any()))

    def test_a_proxy_whose_month_ends_at_the_label_cutoff_is_admitted(self):
        """The cutoff is inclusive: a month ending exactly at ``label_known_by`` was known."""
        labels = self.build(
            label_known_by=pd.Period("2000-06", freq="M").end_time,
            proxy_first_vintage={"PAYNSA": pd.Timestamp("2000-10-31")},
        )
        self.assertTrue(bool(labels.proxy_mask[5, 1]))
        self.assertFalse(bool(labels.proxy_mask[6, 1]))

    def test_after_the_first_vintage_an_unpublished_value_is_masked(self):
        labels = self.build()
        # Origin 2000-08 is past the vintage and PAYNSA is unpublished there.
        self.assertFalse(bool(labels.proxy_mask[7, 1]))
        self.assertFalse(bool(labels.publication_mask[7, 1]))
        self.assertFalse(bool(labels.fit_mask[7, 1]))
        self.assertTrue(bool(torch.isnan(labels.labels[7, 1])))

    def test_cpi_can_be_proxied_before_its_first_vintage(self):
        labels = self.build(
            proxy_nodes=("CPIAUCNS",),
            proxy_first_vintage={"CPIAUCNS": self.FIRST_VINTAGE},
        )
        self.assertTrue(bool(labels.proxy_mask[:6, 0].all()))
        self.assertFalse(bool(labels.proxy_mask[6:, 0].any()))
        self.assertFalse(bool(labels.proxy_mask[:, 1].any()))
        self.assertFalse(bool(labels.publication_mask[0, 0]))
        self.assertTrue(bool(labels.fit_mask[0, 0]))

    def test_a_proxy_claim_that_is_not_the_oldest_vintage_raises(self):
        latest = levels_table()
        latest.loc[:, "PAYNSA"] = latest.loc[:, "PAYNSA"] + 1.0     # a later revision
        with self.assertRaisesRegex(AuxiliaryLabelError, "is not the oldest vintage"):
            self.build(proxy_oldest_levels=latest)

    def test_a_proxy_without_metadata_is_refused_rather_than_admitted(self):
        for missing in ({"proxy_first_vintage": None}, {"proxy_oldest_levels": None}):
            with self.subTest(missing=missing):
                with self.assertRaises(AuxiliaryLabelError):
                    self.build(**missing)

    def test_a_proxy_vintage_naming_the_wrong_nodes_is_refused(self):
        with self.assertRaisesRegex(AuxiliaryLabelError, "must name exactly the proxy nodes"):
            self.build(proxy_first_vintage={"CPIAUCNS": self.FIRST_VINTAGE})

    def test_a_proxy_node_outside_the_table_is_refused(self):
        with self.assertRaisesRegex(AuxiliaryLabelError, "is not a target of this table"):
            self.build(proxy_nodes=("UNRATE",))


class PerEndpointAdmissionTests(unittest.TestCase):
    """D.1 admits each endpoint of ``values[t + h] - values[t]`` on its own.

    The label reads two months, so one flag on the origin cannot stand for both:
    a pre-vintage origin must not carry an endpoint that is merely unpublished,
    while a proxied origin beside an already-published endpoint is legitimate.
    """

    FIRST_VINTAGE = pd.Timestamp("2000-07-31")
    CUTOFF = "2005-01-31"

    def unpublished(self) -> pd.DataFrame:
        """Neither node is published inside the 2005 information set."""
        dates = published()
        dates["PAYNSA"] = pd.Timestamp("2010-01-31")
        dates["CPIAUCNS"] = pd.Timestamp("2010-01-31")
        return dates

    def build(self, levels: pd.DataFrame, dates: pd.DataFrame, *, horizon: int = 1):
        return build_auxiliary_labels(
            levels,
            horizon=horizon,
            target_node="CPIAUCNS",
            auxiliary_nodes=("PAYNSA",),
            endpoint_known_at=dates,
            label_known_by=self.CUTOFF,
            proxy_nodes=("PAYNSA",),
            proxy_first_vintage={"PAYNSA": self.FIRST_VINTAGE},
            proxy_oldest_levels=levels_table(),
        )

    def test_a_proxied_origin_cannot_carry_a_later_revision_of_the_endpoint(self):
        """The reviewer's leak: June before the July vintage, July revised after the cutoff."""
        levels = levels_table()
        levels.loc[MONTHS[6], "PAYNSA"] = levels.loc[MONTHS[6], "PAYNSA"] + 5.0   # a revision
        labels = self.build(levels, self.unpublished())
        # The origin (2000-06) is before the first vintage and is the oldest vintage.
        self.assertTrue(bool(labels.proxy_mask[5, 1]))
        # The endpoint (2000-07) is neither published nor the oldest vintage.
        self.assertFalse(bool(labels.endpoint_publication_mask[5, 1]))
        self.assertFalse(bool(labels.endpoint_proxy_mask[5, 1]))
        self.assertFalse(bool(labels.publication_mask[5, 1]))
        self.assertFalse(bool(labels.fit_mask[5, 1]))
        self.assertTrue(bool(torch.isnan(labels.labels[5, 1])))

    def test_a_proxied_origin_beside_a_published_endpoint_is_admitted(self):
        """The mixed case: the origin needs the proxy, the endpoint the cutoff covers."""
        dates = self.unpublished()
        dates.loc[MONTHS[6], "PAYNSA"] = pd.Timestamp("2000-08-31")
        labels = self.build(levels_table(), dates)
        self.assertTrue(bool(labels.proxy_mask[5, 1]))
        self.assertFalse(bool(labels.origin_publication_mask[5, 1]))
        self.assertTrue(bool(labels.endpoint_publication_mask[5, 1]))
        # Not both published, so the combined claim is False — and the label is still admitted.
        self.assertFalse(bool(labels.publication_mask[5, 1]))
        self.assertTrue(bool(labels.fit_mask[5, 1]))
        self.assertAlmostEqual(float(labels.labels[5, 1]), (106.0 - 105.0) / 1.0, places=6)

    def test_both_endpoints_before_the_first_vintage_are_admitted_as_proxies(self):
        labels = self.build(levels_table(), self.unpublished())
        # Origin 2000-02 has endpoint 2000-03: both precede the 2000-07 vintage.
        self.assertTrue(bool(labels.proxy_mask[1, 1]))
        self.assertTrue(bool(labels.endpoint_proxy_mask[1, 1]))
        self.assertFalse(bool(labels.publication_mask[1, 1]))
        self.assertTrue(bool(labels.fit_mask[1, 1]))
        self.assertAlmostEqual(float(labels.labels[1, 1]), (103.0 - 102.0) / 1.0, places=6)

    def test_an_endpoint_proxy_that_is_not_the_oldest_vintage_raises(self):
        levels = levels_table()
        levels.loc[MONTHS[2], "PAYNSA"] = levels.loc[MONTHS[2], "PAYNSA"] + 7.0
        with self.assertRaisesRegex(AuxiliaryLabelError, "is not the oldest vintage"):
            self.build(levels, self.unpublished())


class ContractTests(unittest.TestCase):
    def test_an_unapproved_horizon_is_refused(self):
        with self.assertRaises(AuxiliaryLabelError):
            build_auxiliary_labels(
                levels_table(), horizon=2, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
            )

    def test_the_target_cannot_also_be_an_auxiliary_node(self):
        with self.assertRaises(AuxiliaryLabelError):
            build_auxiliary_labels(
                levels_table(),
                horizon=1,
                target_node="CPIAUCNS",
                auxiliary_nodes=("CPIAUCNS",),
            )

    def test_duplicate_and_missing_nodes_are_refused(self):
        with self.assertRaises(AuxiliaryLabelError):
            build_auxiliary_labels(
                levels_table(),
                horizon=1,
                target_node="CPIAUCNS",
                auxiliary_nodes=("PAYNSA", "PAYNSA"),
            )
        with self.assertRaises(AuxiliaryLabelError):
            build_auxiliary_labels(
                levels_table(),
                horizon=1,
                target_node="CPIAUCNS",
                auxiliary_nodes=("UNRATE",),
            )

    def test_the_column_order_is_cpi_then_the_auxiliary_nodes(self):
        labels = build_auxiliary_labels(
            levels_table(), horizon=1, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        self.assertEqual(labels.node_ids, ("CPIAUCNS", "PAYNSA"))
        self.assertEqual(labels.columns, 2)
        self.assertEqual(tuple(labels.labels.shape), (12, 2))


class CausalityTests(unittest.TestCase):
    def test_a_later_level_never_changes_an_earlier_label(self):
        base = levels_table()
        perturbed = base.copy()
        perturbed.loc[MONTHS[6]:, "PAYNSA"] = perturbed.loc[MONTHS[6]:, "PAYNSA"] + 1000.0
        perturbed.loc[MONTHS[6]:, "CPIAUCNS"] = perturbed.loc[MONTHS[6]:, "CPIAUCNS"] + 5.0
        before = build_auxiliary_labels(
            base, horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        after = build_auxiliary_labels(
            perturbed, horizon=3, target_node="CPIAUCNS", auxiliary_nodes=("PAYNSA",)
        )
        # Origin 2 has endpoint 5, so nothing from month 6 onward may reach it.
        torch.testing.assert_close(before.labels[2], after.labels[2], rtol=0, atol=0)
        self.assertEqual(before.endpoint_mask[2].tolist(), after.endpoint_mask[2].tolist())
        # Origin 3 has endpoint 6, so it does move: the mask is what changes, not the origin.
        self.assertFalse(bool(torch.equal(before.labels[3], after.labels[3])))


def _events(series, rows):
    """Event rows ``(period_start, period_end, known_at, value, version)`` for one series."""
    frame = pd.DataFrame(rows, columns=["period_start", "period_end", "known_at", "value", "version"])
    frame.insert(0, "series", series)
    for key in ("period_start", "period_end", "known_at"):
        frame[key] = pd.to_datetime(frame[key])
    return frame


def _monthly(series, month, known_at, value, version="v1"):
    period = pd.Period(month, freq="M")
    return (period.start_time.normalize(), period.end_time.normalize(), known_at, value, version)


def _aggregate(series, snap):
    """Stand-in for the notebook's monthly aggregation: mean of the month, latest release."""
    if snap.empty:
        return pd.DataFrame(columns=["ref_month", "value", "last_known_at"])
    block = snap.assign(ref_month=snap["period_end"].dt.to_period("M"))
    grouped = block.groupby("ref_month")
    return pd.DataFrame(
        {"value": grouped["value"].mean(), "last_known_at": grouped["known_at"].max()}
    ).reset_index()


def _identity(frame):
    return frame


def _build(events_by_series, months, *, nodes, first_vintages=None, represent=_identity):
    return first_release_levels(
        events_by_series, months, nodes=nodes, first_vintages=first_vintages or {},
        aggregate=_aggregate, represent=represent,
    )


GRID = pd.period_range("2000-01", periods=6, freq="M")


class FirstReleaseLevelsTests(unittest.TestCase):
    def test_first_release_takes_the_earliest_disclosure(self):
        events = _events("A", [
            _monthly("A", "2000-01", "2000-02-15", 1.0, "v1"),
            _monthly("A", "2000-01", "2000-03-15", 2.0, "v2"),
        ])
        aux = _build({"A": events}, GRID, nodes=("A",))
        self.assertIsInstance(aux, AuxLevels)
        self.assertEqual(float(aux.levels.loc[GRID[0], "A"]), 1.0)
        self.assertEqual(aux.endpoint_known_at.loc[GRID[0], "A"], pd.Timestamp("2000-02-15"))

    def test_endpoint_known_at_is_the_months_latest_first_print(self):
        days = [("2000-01-03", "2000-01-04", 1.0), ("2000-01-20", "2000-01-25", 3.0)]
        events = _events("D", [
            (pd.Timestamp(day), pd.Timestamp(day), pd.Timestamp(known), value, "v1")
            for day, known, value in days
        ] + [(pd.Timestamp("2000-01-03"), pd.Timestamp("2000-01-03"), pd.Timestamp("2000-03-01"), 9.0, "v2")])
        aux = _build({"D": events}, GRID, nodes=("D",))
        self.assertEqual(aux.endpoint_known_at.loc[GRID[0], "D"], pd.Timestamp("2000-01-25"))
        self.assertEqual(float(aux.levels.loc[GRID[0], "D"]), 2.0)  # mean of first prints

    def test_oldest_levels_come_from_the_earliest_vintage(self):
        events = _events("A", [
            _monthly("A", "2000-01", "2000-03-01", 1.0, "v1"),
            _monthly("A", "2000-02", "2000-03-01", 2.0, "v1"),
            _monthly("A", "2000-01", "2000-04-01", 1.5, "v2"),
            _monthly("A", "2000-03", "2000-04-01", 3.0, "v1"),
        ])
        aux = _build({"A": events}, GRID, nodes=("A",))
        self.assertEqual(aux.oldest_levels["A"].iloc[:2].tolist(), [1.0, 2.0])
        self.assertTrue(np.isnan(aux.oldest_levels.loc[GRID[2], "A"]))
        self.assertEqual(float(aux.levels.loc[GRID[2], "A"]), 3.0)

    def test_missing_oldest_cell_is_nulled_and_listed(self):
        events = _events("A", [
            _monthly("A", "2000-01", "2000-04-10", 1.0),
            _monthly("A", "2000-02", "2000-04-10", 2.0),
            _monthly("A", "2000-03", "2000-04-20", 3.0),   # first print after the first vintage
            _monthly("A", "2000-04", "2000-05-20", 4.0),
        ])
        first_vintages = {"A": pd.Timestamp("2000-04-10")}
        aux = _build({"A": events}, GRID, nodes=("A",), first_vintages=first_vintages)
        self.assertTrue(np.isnan(aux.levels.loc[GRID[2], "A"]))
        self.assertEqual(aux.nulled_cells, (("A", GRID[2]),))
        self.assertEqual(float(aux.levels.loc[GRID[3], "A"]), 4.0)
        # The labels builder accepts the result: no "not the oldest vintage" refusal.
        build_auxiliary_labels(
            aux.levels.assign(B=aux.levels["A"]),
            horizon=1, target_node="A", auxiliary_nodes=("B",), label_bound="2100-01",
            endpoint_known_at=aux.endpoint_known_at.assign(B=aux.endpoint_known_at["A"]),
            label_known_by="2001-01-01", proxy_nodes=("A",), proxy_first_vintage=first_vintages,
            proxy_oldest_levels=aux.oldest_levels,
        )

    def test_missing_month_is_not_forward_filled(self):
        events = _events("A", [
            _monthly("A", "2000-01", "2000-02-15", 1.0),
            _monthly("A", "2000-03", "2000-04-15", 3.0),
        ])
        aux = _build({"A": events}, GRID, nodes=("A",))
        self.assertTrue(np.isnan(aux.levels.loc[GRID[1], "A"]))
        self.assertTrue(pd.isna(aux.endpoint_known_at.loc[GRID[1], "A"]))
        self.assertTrue(np.isnan(aux.oldest_levels.loc[GRID[1], "A"]))

    def test_admitted_labels_use_only_events_known_by_the_cutoff(self):
        rng = np.random.default_rng(20251115)
        months = pd.period_range("2000-01", periods=24, freq="M")
        nodes = ("A", "B")
        for _ in range(50):
            rows = {"A": [], "B": []}
            for series in nodes:
                for month in months:
                    for version in range(int(rng.integers(1, 4))):
                        known = month.end_time.normalize() + pd.Timedelta(days=int(rng.integers(1, 40)) * 3 + version)
                        rows[series].append(_monthly(series, month, known, float(rng.normal()) + 10, f"v{version}"))
            events = {s: _events(s, r) for s, r in rows.items()}
            cutoff = pd.Timestamp("2000-06-01") + pd.Timedelta(days=int(rng.integers(0, 700)))
            full = _build(events, months, nodes=nodes)
            kept = {s: e.loc[e["known_at"] <= cutoff] for s, e in events.items()}
            part = _build(kept, months, nodes=nodes)
            horizon = int(rng.choice([1, 3]))
            args = dict(horizon=horizon, target_node="A", auxiliary_nodes=("B",), label_bound="2100-01")
            admitted = build_auxiliary_labels(
                full.levels, endpoint_known_at=full.endpoint_known_at, label_known_by=cutoff, **args
            )
            rebuilt = build_auxiliary_labels(part.levels, **args)
            mask = admitted.fit_mask
            torch.testing.assert_close(admitted.labels[mask], rebuilt.labels[mask], rtol=0, atol=0)
            self.assertTrue(bool(mask.any()) or cutoff < pd.Timestamp("2000-09-01"))

    def test_cpi_column_is_the_first_disclosed_target(self):
        events = _events("CPI", [
            _monthly("CPI", "2000-01", "2000-02-15", 100.0, "v1"),
            _monthly("CPI", "2000-01", "2000-03-15", 101.0, "v2"),
            _monthly("CPI", "2000-02", "2000-03-15", 102.0, "v1"),
        ])
        aux = _build({"CPI": events}, GRID, nodes=("CPI",), represent=np.log)
        expected = np.log(np.array([100.0, 102.0]))
        np.testing.assert_allclose(aux.levels["CPI"].to_numpy()[:2], expected, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
