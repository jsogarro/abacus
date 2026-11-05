"""Invariants 9 and 11 as callable assertions: publication lags and construction overlap.

Every test asserts the refusal. A guard that only passes on good input is decoration.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from abacus_core import timing
from abacus_core.experiment_contracts import ContractViolation, EdgeSet
from abacus_core.model.invariants import (
    CONSTRUCTION_OVERLAP_PAIRS,
    assert_no_overlap_anywhere,
    assert_publication_lags,
)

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
        extra = {("B", STAMP): ("2020-01", "2020-02"), ("B", "2020-05-31"): ("2020-02", "2020-03"),
                 ("Z", STAMP): ("2020-02", "2020-03")}
        self.assertEqual(assert_publication_lags(history(late), ORIGIN, LAGS, extra),
                         frozenset({("B", STAMP)}))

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


FROZEN = json.loads(
    (Path(__file__).resolve().parents[2] / "config" / "frozen_series_config_v1.json").read_text()
)
PAIRS = CONSTRUCTION_OVERLAP_PAIRS
CLEAN_PAIR = ("CPIAUCNS", "UNRATENSA")


def an_edgeset(edges: list[tuple[str, str]], arm: str = "arm1") -> EdgeSet:
    """A real EdgeSet with no excluded pairs, so the constructor admits an overlap edge."""
    months = pd.date_range("1990-01-31", "2005-12-31", freq="ME")
    policy = timing.TimingPolicy(
        mode="rolling", rolling_window_years=10, validation_months=0, test_months=12,
        embargo_months=3, purge_months=1, rolling_status="verified",
    )
    fold = timing.build_monthly_folds(months, policy, n_folds=None, min_train_months=1)[0]
    return EdgeSet(fold, edges, "granger", arm, 6, fold.train_start, fold.train_end, horizon=1)


def results(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["cause", "effect", "status"])


def entry(
    family: list[tuple[str, str]] | None = None,
    edges: list[tuple[str, str]] | None = None,
    rows: list[tuple[str, str, str]] | None = None,
    arm: str = "arm1",
) -> dict[str, object]:
    return {
        "edgeset": an_edgeset(edges or [CLEAN_PAIR], arm),
        "family": family if family is not None else [CLEAN_PAIR],
        "results": results(rows if rows is not None else [(*CLEAN_PAIR, "tested")]),
    }


class OverlapGuardTests(unittest.TestCase):
    def test_frozen_overlap_identity(self) -> None:
        self.assertEqual(
            CONSTRUCTION_OVERLAP_PAIRS,
            tuple(tuple(pair) for pair in FROZEN["construction_overlap_pairs"]),
        )
        nodes = {FROZEN["node_set"]["target"], *FROZEN["node_set"]["predictors"]}
        self.assertEqual(len(nodes), 30)
        self.assertLessEqual({node for pair in PAIRS for node in pair}, nodes)

    def test_family_overlap_rejected_in_both_directions(self) -> None:
        for pair in PAIRS:
            for directed in (pair, pair[::-1]):
                with self.subTest(directed=directed):
                    cache = {(0, 1): entry(family=[CLEAN_PAIR, directed])}
                    with self.assertRaisesRegex(ContractViolation, "family"):
                        assert_no_overlap_anywhere(cache, PAIRS)

    def test_graph_and_tested_row_overlap_rejected(self) -> None:
        pair = PAIRS[2]
        cases = {
            "graph": (entry(edges=[pair[::-1]]), "graph edge"),
            "tested": (entry(rows=[(*pair, "tested")]), "tested row"),
        }
        for name, (bad, message) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ContractViolation, message):
                    assert_no_overlap_anywhere({(3, 6): bad}, PAIRS)

    def test_diagnostic_overlap_rows_and_unrelated_pairs_pass(self) -> None:
        rows = [(*CLEAN_PAIR, "tested"), (*PAIRS[0], "overlap"), (*PAIRS[0][::-1], "overlap")]
        assert_no_overlap_anywhere({(0, 1): entry(rows=rows)}, PAIRS)

    def test_guard_checks_every_cache_entry_and_arm(self) -> None:
        cache = {
            (0, 1): entry(),
            (1, 1): entry(),
            (2, 3): entry(family=[PAIRS[4][::-1]], arm="arm2"),
        }
        with self.assertRaisesRegex(ContractViolation, r"fold 2 h 3 arm arm2: family"):
            assert_no_overlap_anywhere(cache, PAIRS)


if __name__ == "__main__":
    unittest.main()
