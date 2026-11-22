"""Boundary guards in the tuning package that no other suite pins."""

from __future__ import annotations

from dataclasses import replace
import unittest

import pandas as pd

from abacus_core.tuning.graph import _MEASUREMENT_COLUMNS, filter_family
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID
from abacus_core.tuning.providers import ReadinessError, SyntheticProvider


def _family(*df_resid: int) -> pd.DataFrame:
    rows = {
        "cause": [f"c{i}" for i in range(len(df_resid))],
        "effect": ["e"] * len(df_resid),
        "status": ["tested"] * len(df_resid),
        "df_resid": list(df_resid),
        "n_obs": [100] * len(df_resid),
    }
    for column in _MEASUREMENT_COLUMNS:
        rows[column] = [0.5] * len(df_resid)
    return pd.DataFrame(rows)


class ResidualDfFloorTests(unittest.TestCase):
    def test_a_row_exactly_at_the_floor_stays_tested(self) -> None:
        out = filter_family(_family(19, 20, 21), 20).set_index("cause")
        self.assertEqual(out.loc["c0", "status"], "insufficient_df")
        self.assertTrue(out.loc["c0", list(_MEASUREMENT_COLUMNS)].isna().all())
        for cause in ("c1", "c2"):
            self.assertEqual(out.loc[cause, "status"], "tested")
            self.assertFalse(out.loc[cause, list(_MEASUREMENT_COLUMNS)].isna().any())
        self.assertEqual(out.loc["c0", "df_resid"], 19)


class ValidationFoldRangeTests(unittest.TestCase):
    def test_a_test_fold_is_refused(self) -> None:
        inputs = SyntheticProvider().canonical_inputs
        fold = inputs.folds[1][0]
        self.assertLess(fold.fold_id, FIRST_TEST_FOLD_ID)
        with self.assertRaisesRegex(ReadinessError, "not a validation fold; tuning may not read"):
            replace(inputs, folds={1: (replace(fold, fold_id=FIRST_TEST_FOLD_ID),)})
        self.assertEqual(FIRST_TEST_FOLD_ID, 40)


if __name__ == "__main__":
    unittest.main()
