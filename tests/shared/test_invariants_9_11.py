"""Invariants 9 and 11 as callable assertions: publication lags and construction overlap.

Every test asserts the refusal. A guard that only passes on good input is decoration.
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.invariants import assert_publication_lags

ORIGIN = pd.Timestamp("2020-04-30")
LAGS = {"A": 1, "B": 2, "C": 3}
STAMP = "2020-04-30"


def history(last: dict[str, str]) -> pd.DataFrame:
    """Monthly history through 2020-04 where each series ends at its own last month."""
    index = pd.period_range("2019-01", "2020-04", freq="M")
    frame = pd.DataFrame(1.0, index=index, columns=list(last))
    for series, month in last.items():
        frame.loc[index > pd.Period(month), series] = np.nan
    return frame


ON_LAG = {"A": "2020-03", "B": "2020-02", "C": "2020-01"}


class PublicationLagTests(unittest.TestCase):
    def test_exact_lags_pass(self) -> None:
        self.assertEqual(assert_publication_lags(history(ON_LAG), ORIGIN, LAGS, {}), frozenset())

    def test_exact_frozen_shortfall_returns_its_key(self) -> None:
        late = {**ON_LAG, "B": "2020-01"}
        used = assert_publication_lags(
            history(late), ORIGIN, LAGS, {("B", STAMP): ("2020-01", "2020-02")}
        )
        self.assertEqual(used, frozenset({("B", STAMP)}))

    def test_late_reference_raises(self) -> None:
        """A matching frozen record must not excuse a look-ahead: only the lag check can refuse it."""
        for series, month, expected in (
            ("A", "2020-04", "2020-03"), ("B", "2020-03", "2020-02"), ("C", "2020-02", "2020-01"),
        ):
            with self.subTest(series=series):
                with self.assertRaisesRegex(ContractViolation, f"{series} at {STAMP}"):
                    assert_publication_lags(
                        history({**ON_LAG, series: month}), ORIGIN, LAGS,
                        {(series, STAMP): (month, expected)},
                    )

    def test_unlisted_shortfall_raises(self) -> None:
        with self.assertRaisesRegex(ContractViolation, f"C at {STAMP}"):
            assert_publication_lags(history({**ON_LAG, "C": "2019-12"}), ORIGIN, LAGS, {})

    def test_exception_requires_exact_origin_and_months(self) -> None:
        short = history({**ON_LAG, "B": "2020-01"})
        good = ("2020-01", "2020-02")
        cases = {
            "wrong origin": {("B", "2020-05-31"): good},
            "wrong series": {("A", STAMP): good},
            "wrong last_ref": {("B", STAMP): ("2019-12", "2020-02")},
            "wrong expected": {("B", STAMP): ("2020-01", "2020-03")},
        }
        for name, exceptions in cases.items():
            with self.subTest(name):
                with self.assertRaises(ContractViolation):
                    assert_publication_lags(short, ORIGIN, LAGS, exceptions)

    def test_stale_exception_raises(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "on lag but frozen"):
            assert_publication_lags(
                history(ON_LAG), ORIGIN, LAGS, {("B", STAMP): ("2020-01", "2020-02")}
            )

    def test_missing_required_history_raises(self) -> None:
        full = history(ON_LAG)
        all_nan = full.copy()
        all_nan["C"] = np.nan
        cases = {
            "missing column": full.drop(columns="C"),
            "all missing": all_nan,
            "not a period index": full.set_axis(full.index.to_timestamp()),
        }
        for name, frame in cases.items():
            with self.subTest(name):
                with self.assertRaises(ContractViolation):
                    assert_publication_lags(frame, ORIGIN, LAGS, {("C", STAMP): ("2020-01", "2020-01")})

    def test_all_missing_is_not_authorised_by_an_exception(self) -> None:
        frame = history(ON_LAG)
        frame["C"] = np.nan
        with self.assertRaisesRegex(ContractViolation, "no observed value"):
            assert_publication_lags(frame, ORIGIN, LAGS, {("C", STAMP): ("nan", "2020-01")})

    def test_input_history_is_unmodified(self) -> None:
        frame = history(ON_LAG)
        before = frame.copy()
        assert_publication_lags(frame, ORIGIN, LAGS, {})
        pd.testing.assert_frame_equal(frame, before)


if __name__ == "__main__":
    unittest.main()
