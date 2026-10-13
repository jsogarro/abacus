"""Task 4.1.1: window datasets never reach past the origin."""
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from abacus_core.model.dataset import Sample, WindowDataset
from abacus_core.model.tensors import OBSERVED, VALUE, build_panel_tensor, fit_node_scaler

NODES = ("cpi", "oil", "late")
MONTHS = 40
LOOKBACK = 6


def panel(offset: float = 0.0, nodes=NODES, seasonal=frozenset()):
    index = pd.period_range("2000-01", periods=MONTHS, freq="M")
    values = np.arange(MONTHS, dtype=float)[:, None] + np.array([0.0, 100.0, 200.0]) + offset
    data = pd.DataFrame(values, index=index, columns=list(NODES))
    data.loc[: index[29], "late"] = np.nan
    scaler = fit_node_scaler(data, nodes, tuple(range(MONTHS)))
    scaler = type(scaler)(scaler.node_ids, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))  # identity: values readable
    return build_panel_tensor(data, nodes, seasonal, scaler)


def targets() -> torch.Tensor:
    values = torch.arange(MONTHS, dtype=torch.float32) * 10.0
    values[35:] = float("nan")
    return values


class WindowDatasetTests(unittest.TestCase):
    def test_window_ends_at_the_origin_and_never_after(self):
        dataset = WindowDataset([(panel(), 20)], targets(), LOOKBACK)
        sample = dataset[0]
        self.assertEqual(tuple(sample.x.shape), (LOOKBACK, 3, 6))
        self.assertEqual(sample.x[:, 0, VALUE].tolist(), [15.0, 16.0, 17.0, 18.0, 19.0, 20.0])
        self.assertEqual(int(sample.origin), 20)
        self.assertEqual(float(sample.y), 200.0)
        self.assertTrue(bool(sample.y_mask))

    def test_changing_the_panel_after_the_origin_changes_nothing(self):
        base = panel()
        later = panel()
        later.features[21:] += 999.0
        a = WindowDataset([(base, 20)], targets(), LOOKBACK)[0]
        b = WindowDataset([(later, 20)], targets(), LOOKBACK)[0]
        self.assertTrue(torch.equal(a.x, b.x))

    def test_early_origin_is_left_padded_as_unobserved(self):
        sample = WindowDataset([(panel(), 2)], targets(), LOOKBACK)[0]
        self.assertEqual(tuple(sample.x.shape), (LOOKBACK, 3, 6))
        self.assertEqual(sample.x[:, 0, OBSERVED].tolist(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(sample.x[:, 0, VALUE].tolist(), [0.0, 0.0, 0.0, 0.0, 1.0, 2.0])

    def test_node_with_no_observed_month_in_the_window_is_absent(self):
        sample = WindowDataset([(panel(), 20)], targets(), LOOKBACK)[0]
        self.assertEqual(sample.node_present.tolist(), [True, True, False])
        self.assertTrue(torch.equal(sample.x[:, 2], torch.zeros(LOOKBACK, 6)))
        present = WindowDataset([(panel(), 32)], targets(), LOOKBACK)[0]
        self.assertEqual(present.node_present.tolist(), [True, True, True])

    def test_an_absent_seasonal_node_carries_no_calendar_terms(self):
        seasonal = panel(seasonal=frozenset({"late"}))
        self.assertGreater(float(seasonal.features[15:21, 2, 2:].abs().sum()), 0.0)   # the panel has them
        sample = WindowDataset([(seasonal, 20)], targets(), LOOKBACK)[0]
        self.assertFalse(bool(sample.node_present[2]))
        self.assertTrue(torch.equal(sample.x[:, 2], torch.zeros(LOOKBACK, 6)))

    def test_origin_zero_is_a_valid_origin(self):
        sample = WindowDataset([(panel(), 0)], targets(), LOOKBACK)[0]
        self.assertEqual(sample.x[:, 0, OBSERVED].tolist(), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(float(sample.y), 0.0)
        self.assertTrue(bool(sample.y_mask))

    def test_an_infinite_label_is_masked(self):
        values = targets()
        values[20] = float("inf")
        sample = WindowDataset([(panel(), 20)], values, LOOKBACK)[0]
        self.assertFalse(bool(sample.y_mask))
        self.assertEqual(float(sample.y), 0.0)

    def test_the_dataset_keeps_its_own_copy_of_the_targets(self):
        values = targets()
        dataset = WindowDataset([(panel(), 20)], values, LOOKBACK)
        values[20] = -1.0
        self.assertEqual(float(dataset[0].y), 200.0)

    def test_panels_with_different_node_orders_are_refused(self):
        """Same nodes, different order: index 0 would mean CPI in one sample and oil in the next."""
        reordered = panel(nodes=("oil", "cpi", "late"))
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20), (reordered, 21)], targets(), LOOKBACK)

    def test_origin_is_an_integer_position(self):
        sample = WindowDataset([(panel(), 20)], targets(), LOOKBACK)[0]
        self.assertEqual(sample.origin.dtype, torch.int64)

    def test_one_label_per_target_with_its_own_mask(self):
        """The forecast-all arm supervises every node, and each label can be missing on its own."""
        labels = torch.stack([targets(), targets() + 1.0, targets() + 2.0], dim=1)   # [months, 3]
        labels[20, 1] = float("nan")
        dataset = WindowDataset([(panel(), 20), (panel(), 21)], labels, LOOKBACK)
        sample = dataset[0]
        self.assertEqual(tuple(sample.y.shape), (3,))
        self.assertEqual(sample.y.tolist(), [200.0, 0.0, 202.0])
        self.assertEqual(sample.y_mask.tolist(), [True, False, True])
        batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        self.assertEqual(tuple(batch.y.shape), (2, 3))
        self.assertEqual(tuple(batch.y_mask.shape), (2, 3))
        self.assertEqual(batch.y_mask.tolist(), [[True, False, True], [True, True, True]])

    def test_a_single_target_stays_a_scalar(self):
        sample = WindowDataset([(panel(), 20)], targets(), LOOKBACK)[0]
        self.assertEqual(tuple(sample.y.shape), ())
        self.assertEqual(tuple(sample.y_mask.shape), ())

    def test_missing_label_is_masked_not_invented(self):
        sample = WindowDataset([(panel(), 36)], targets(), LOOKBACK)[0]
        self.assertFalse(bool(sample.y_mask))
        self.assertEqual(float(sample.y), 0.0)

    def test_each_sample_reads_its_own_panel(self):
        dataset = WindowDataset([(panel(), 20), (panel(offset=0.5), 21)], targets(), LOOKBACK)
        self.assertEqual(float(dataset[0].x[-1, 0, VALUE]), 20.0)
        self.assertEqual(float(dataset[1].x[-1, 0, VALUE]), 21.5)

    def test_default_collate_gives_the_4d_tensor(self):
        dataset = WindowDataset([(panel(), origin) for origin in range(10, 18)], targets(), LOOKBACK)
        batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=False)))
        self.assertIsInstance(batch, Sample)
        self.assertEqual(tuple(batch.x.shape), (4, LOOKBACK, 3, 6))
        self.assertEqual(tuple(batch.node_present.shape), (4, 3))
        self.assertEqual(batch.origin.tolist(), [10, 11, 12, 13])

    def test_rejects_bad_construction(self):
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20)], targets(), 0)
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), MONTHS)], targets(), LOOKBACK)
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), -1)], targets(), LOOKBACK)
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20)], targets()[:-1], LOOKBACK)
        with self.assertRaises(ValueError):
            WindowDataset([], targets(), LOOKBACK)
        for lookback in (True, 2.5):
            with self.subTest(lookback=lookback), self.assertRaises(ValueError):
                WindowDataset([(panel(), 20)], targets(), lookback)
        for origin in (True, 20.0):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                WindowDataset([(panel(), origin)], targets(), LOOKBACK)
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20)], targets().reshape(1, -1), LOOKBACK)     # months on the wrong axis
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20)], targets().reshape(MONTHS, 1, 1), LOOKBACK)
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20)], torch.zeros(MONTHS, 0), LOOKBACK)

    def test_panels_on_different_month_grids_are_refused(self):
        """Same length, shifted one month: positions would name different months."""
        shifted = panel()
        shifted = type(shifted)(shifted.features, shifted.months.shift(1), shifted.node_ids)
        with self.assertRaises(ValueError):
            WindowDataset([(panel(), 20), (shifted, 21)], targets(), LOOKBACK)


if __name__ == "__main__":
    unittest.main()
