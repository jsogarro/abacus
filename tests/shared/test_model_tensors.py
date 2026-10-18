"""Task 4.1.2: the panel tensor, its Fourier terms and its missing-value rule."""
import unittest

import numpy as np
import pandas as pd
import torch

from abacus_core.model.tensors import (
    FEATURE_NAMES, OBSERVED, VALUE, PanelError, PanelTensor, build_panel_tensor, fit_node_scaler, fourier2,
)

NODES = ("cpi", "oil", "rate")
SEASONAL = frozenset({"cpi", "oil"})


def frame(months: int = 24) -> pd.DataFrame:
    index = pd.period_range("2000-01", periods=months, freq="M")
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(months, 3)), index=index, columns=list(NODES))
    data.loc[index[-2]:, "oil"] = np.nan        # ragged edge: publication lag
    data.loc[: index[5], "rate"] = np.nan       # late-starting series
    return data


class FourierTests(unittest.TestCase):
    def test_shape_period_and_known_values(self):
        terms = fourier2(pd.period_range("2000-01", periods=24, freq="M"))
        self.assertEqual(terms.shape, (24, 4))
        np.testing.assert_allclose(terms[:12], terms[12:], atol=1e-12)
        np.testing.assert_allclose(terms[2], [1.0, 0.0, 0.0, -1.0], atol=1e-12)  # March


class ScalerTests(unittest.TestCase):
    def test_fit_reads_only_fit_positions(self):
        base = frame()
        changed = base.copy()
        changed.iloc[12:] = changed.iloc[12:] + 1000.0
        fit = tuple(range(12))
        self.assertEqual(fit_node_scaler(base, NODES, fit), fit_node_scaler(changed, NODES, fit))

    def test_constant_and_unobserved_nodes_pass_through(self):
        data = frame()
        data["cpi"] = 3.0
        data["rate"] = np.nan
        scaler = fit_node_scaler(data, NODES, tuple(range(12)))
        self.assertEqual((scaler.mean[0], scaler.scale[0]), (0.0, 1.0))
        self.assertEqual((scaler.mean[2], scaler.scale[2]), (0.0, 1.0))

    def test_missing_values_in_the_fit_rows_are_excluded_not_read_as_zero(self):
        index = pd.period_range("2000-01", periods=4, freq="M")
        data = pd.DataFrame({"cpi": [1.0, np.nan, 3.0, 50.0]}, index=index)
        scaler = fit_node_scaler(data, ("cpi",), (0, 1, 2))
        self.assertEqual((scaler.mean, scaler.scale), ((2.0,), (1.0,)))

    def test_rejects_infinite_and_duplicate_input(self):
        infinite = frame()
        infinite.iloc[3, 0] = np.inf
        with self.assertRaises(PanelError):
            fit_node_scaler(infinite, NODES, tuple(range(12)))
        with self.assertRaises(PanelError):
            fit_node_scaler(frame(), ("cpi", "cpi", "oil"), tuple(range(12)))

    def test_positions_must_be_exact_integers(self):
        """0.9 and 1.1 would otherwise be cast to rows 0 and 1, and True to row 1."""
        for positions in ((0.9, 1.1), (True, False), (1.0, 2.0), ("1", "2")):
            with self.subTest(positions=positions), self.assertRaises(PanelError):
                fit_node_scaler(frame(), NODES, positions)

    def test_rejects_bad_positions(self):
        for positions in ((), (0, 0), (-1,), (24,)):
            with self.subTest(positions=positions), self.assertRaises(PanelError):
                fit_node_scaler(frame(), NODES, positions)


class PanelTensorTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame()
        self.scaler = fit_node_scaler(self.frame, NODES, tuple(range(12)))
        self.panel = build_panel_tensor(self.frame, NODES, SEASONAL, self.scaler)

    def test_shape_dtype_and_feature_order(self):
        self.assertEqual(tuple(self.panel.features.shape), (24, 3, len(FEATURE_NAMES)))
        self.assertEqual(self.panel.features.dtype, torch.float32)
        self.assertEqual(FEATURE_NAMES[VALUE], "value")
        self.assertEqual(FEATURE_NAMES[OBSERVED], "observed")

    def test_unobserved_months_are_zero_and_flagged_never_filled(self):
        oil = self.panel.features[:, 1]
        self.assertEqual(oil[-2:, OBSERVED].tolist(), [0.0, 0.0])
        self.assertEqual(oil[-2:, VALUE].tolist(), [0.0, 0.0])
        self.assertEqual(oil[:-2, OBSERVED].tolist(), [1.0] * 22)
        rate = self.panel.features[:, 2]
        self.assertEqual(rate[:6, OBSERVED].tolist(), [0.0] * 6)

    def test_training_rows_are_standardised_per_node(self):
        cpi = self.panel.features[:12, 0, VALUE].double()
        self.assertAlmostEqual(float(cpi.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(cpi.std(unbiased=False)), 1.0, places=5)

    def test_fourier_only_on_seasonal_nodes(self):
        calendar = self.panel.features[:, :, 2:]
        expected = torch.from_numpy(fourier2(self.frame.index)).to(torch.float32)
        self.assertTrue(torch.equal(calendar[:, 0], expected))
        self.assertTrue(torch.equal(calendar[:, 1], expected))
        self.assertTrue(torch.equal(calendar[:, 2], torch.zeros(24, 4)))

    def test_a_panel_tensor_must_match_its_months_and_nodes(self):
        with self.assertRaises(PanelError):
            PanelTensor(self.panel.features[:-1], self.panel.months, self.panel.node_ids)
        with self.assertRaises(PanelError):
            PanelTensor(self.panel.features, self.panel.months, self.panel.node_ids[:-1])

    def test_empty_input_is_refused_as_a_panel_error(self):
        with self.assertRaises(PanelError):
            fit_node_scaler(self.frame, (), tuple(range(12)))
        with self.assertRaises(PanelError):
            fit_node_scaler(self.frame.iloc[:0], NODES, (0,))
        with self.assertRaises(PanelError):
            build_panel_tensor(self.frame.iloc[:0], NODES, SEASONAL, self.scaler)

    def test_a_panel_tensor_cannot_hold_non_finite_features(self):
        for bad in (float("nan"), float("inf")):
            features = self.panel.features.clone()
            features[0, 0, VALUE] = bad
            with self.subTest(bad=bad), self.assertRaises(PanelError):
                PanelTensor(features, self.panel.months, self.panel.node_ids)

    def test_rejects_malformed_input(self):
        gap = self.frame.drop(self.frame.index[3])
        stamps = self.frame.set_axis(self.frame.index.to_timestamp())
        infinite = self.frame.copy()
        infinite.iloc[0, 0] = np.inf
        for bad in (gap, stamps, infinite):
            with self.assertRaises(PanelError):
                build_panel_tensor(bad, NODES, SEASONAL, self.scaler)
        with self.assertRaises(PanelError):
            build_panel_tensor(self.frame, ("cpi", "oil", "missing"), SEASONAL, self.scaler)
        with self.assertRaises(PanelError):
            build_panel_tensor(self.frame, ("oil", "cpi", "rate"), SEASONAL, self.scaler)
        with self.assertRaises(PanelError):
            build_panel_tensor(self.frame, NODES, {"not_a_node"}, self.scaler)


if __name__ == "__main__":
    unittest.main()
