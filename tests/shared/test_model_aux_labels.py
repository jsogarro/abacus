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
    build_auxiliary_labels,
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


if __name__ == "__main__":
    unittest.main()
