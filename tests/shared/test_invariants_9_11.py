"""Invariants 9 and 11 as callable assertions: publication lags and construction overlap.

Every test asserts the refusal. A guard that only passes on good input is decoration.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core import timing
from abacus_core.model import invariants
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


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebook" / "Abacus_Unified_STGNN_FINAL.ipynb"
CELL_ID = "inv911-run"
DEFS_ID = "inv911-defs"
MONTH_ENDS = pd.date_range("1990-01-31", "2025-12-31", freq="ME")


def folds(test_months: int) -> dict[int, list[types.SimpleNamespace]]:
    """Fold groupings of the scheduled 2000-01..2025-12 positions, as the notebook's FoldWindows hold them."""
    first, total = 120, 312
    blocks = [range(first + i, first + i + test_months) for i in range(0, total, test_months)]
    return {1: [types.SimpleNamespace(test_positions=tuple(block)) for block in blocks]}


class WiringTests(unittest.TestCase):
    """Runs only the inv911-run cell, with the lag assertion and the history slice stood in."""

    def setUp(self) -> None:
        self.frozen = copy.deepcopy(FROZEN)
        cells = {cell.get("id"): cell for cell in json.loads(NOTEBOOK.read_text())["cells"]}
        self.source = "".join(cells[CELL_ID]["source"])
        self.defs = "".join(cells[DEFS_ID]["source"])

    def run_cell(
        self,
        test_months: int = 12,
        positions: dict[int, list[types.SimpleNamespace]] | None = None,
        observed: object = None,
        nodes: list[str] | None = None,
        source: str | None = None,
        workers: int = 1,
        pid_log: Path | None = None,
    ) -> dict[str, object]:
        """Execute the cell. ``observed(origin_stamp, exceptions)`` is what the stand-in lag assertion returns."""
        node_set = self.frozen["node_set"]
        nodes = nodes if nodes is not None else [node_set["target"], *node_set["predictors"]]
        slices: list[pd.Timestamp] = []
        seen_lags: list[dict[str, int]] = []

        def slice_history(*args: object, **kwargs: object) -> tuple[pd.DataFrame, None]:
            slices.append(pd.Timestamp(str(args[1])))
            return pd.DataFrame(1.0, index=pd.period_range("2019-01", "2020-04", freq="M"), columns=[node_set["target"], *node_set["predictors"]]), None

        def lag_assertion(history: pd.DataFrame, origin: pd.Timestamp, lags: dict[str, int],
                          exceptions: dict[tuple[str, str], tuple[str, str]]) -> frozenset[tuple[str, str]]:
            stamp = origin.strftime("%Y-%m-%d")
            seen_lags.append(lags)
            if pid_log is not None:
                with pid_log.open("a") as handle:
                    handle.write(f"{os.getpid()}\n")
            if observed is not None:
                return observed(stamp, exceptions)  # type: ignore[operator, no-any-return]
            return frozenset(key for key in exceptions if key[1] == stamp)

        overlap_guard = mock.Mock()
        edge_cache = {(0, 1): object()}
        namespace: dict[str, object] = {
            "pd": pd, "t311_frozen": self.frozen, "t312_nodes": nodes,
            "t312_overlap": [tuple(pair) for pair in FROZEN["construction_overlap_pairs"]],
            "t312_folds": positions or folds(test_months), "month_ends": MONTH_ENDS,
            "t311_events_by_series": object(), "t311_policies": object(), "t311_first_vintages": object(),
            "monthly_history_asof": slice_history, "assert_no_overlap_anywhere": overlap_guard,
            "EDGE_CACHE": edge_cache, "GRAPH_WORKERS": workers,
        }
        with mock.patch.object(invariants, "assert_publication_lags", lag_assertion):
            exec(compile(self.defs, DEFS_ID, "exec"), namespace)
            exec(compile(source or self.source, CELL_ID, "exec"), namespace)
        namespace["slices"], namespace["guard"], namespace["cache"] = slices, overlap_guard, edge_cache
        namespace["seen_lags"] = seen_lags
        return namespace

    def test_both_cadences_check_the_same_312_origins_once_each(self) -> None:
        for months in (12, 3):
            with self.subTest(test_months=months):
                ns = self.run_cell(months)
                self.assertEqual(pd.DatetimeIndex(ns["slices"]).tolist(),  # type: ignore[call-overload]
                                 pd.date_range("2000-01-31", "2025-12-31", freq="ME").tolist())
                self.assertEqual(len(ns["inv911_used"]), 106)  # type: ignore[arg-type]
                ns["guard"].assert_called_once_with(ns["cache"], ns["t312_overlap"])  # type: ignore[attr-defined]

    def test_the_run_cell_calls_the_check_and_does_not_define_it(self) -> None:
        self.assertNotIn("def ", self.source)
        self.assertIn("def inv911_check(", self.defs)

    def test_two_forked_workers_give_the_one_worker_result(self) -> None:
        serial = self.run_cell()["inv911_used"]
        forked = self.run_cell(workers=2)["inv911_used"]
        self.assertEqual(forked, serial)
        self.assertEqual(len(forked), 106)  # type: ignore[arg-type]

    def test_workers_above_one_run_the_check_in_other_processes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for workers, expected_here in ((1, True), (2, False)):
                with self.subTest(workers=workers):
                    log = Path(folder) / f"pids-{workers}"
                    self.run_cell(workers=workers, pid_log=log)
                    pids = {int(line) for line in log.read_text().split()}
                    self.assertEqual(os.getpid() in pids, expected_here)
                    self.assertTrue(pids)

    def test_an_incomplete_exception_set_is_rejected_by_forked_workers(self) -> None:
        dropped = self.frozen["invariant9"]["exceptions"][0]
        def observed(stamp: str, exceptions: dict[tuple[str, str], tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset(k for k in exceptions if k[1] == stamp and k != (dropped["series"], dropped["origin"]))
        with self.assertRaises(AssertionError):
            self.run_cell(observed=observed, workers=2)

    def test_skipped_origin_replaced_by_a_duplicate_is_rejected(self) -> None:
        groups = folds(12)
        positions = list(groups[1][3].test_positions)
        positions[5] = positions[4]
        groups[1][3] = types.SimpleNamespace(test_positions=tuple(positions))
        with self.assertRaises(AssertionError):
            self.run_cell(positions=groups)

    def test_a_missing_non_exception_lag_is_rejected(self) -> None:
        with_exception = {record["series"] for record in self.frozen["invariant9"]["exceptions"]}
        quiet = next(series for series in self.frozen["series"] if series not in with_exception)
        del self.frozen["series"][quiet]
        with self.assertRaises(AssertionError):
            self.run_cell()

    def test_an_incomplete_observed_exception_set_is_rejected(self) -> None:
        dropped = self.frozen["invariant9"]["exceptions"][0]
        def observed(stamp: str, exceptions: dict[tuple[str, str], tuple[str, str]]) -> frozenset[tuple[str, str]]:
            return frozenset(k for k in exceptions if k[1] == stamp and k != (dropped["series"], dropped["origin"]))
        with self.assertRaises(AssertionError):
            self.run_cell(observed=observed)

    def test_a_duplicate_exception_record_is_rejected(self) -> None:
        records = self.frozen["invariant9"]["exceptions"]
        records[-1] = dict(records[0])
        with self.assertRaises(AssertionError):
            self.run_cell()

    def test_every_origin_is_checked_against_all_30_frozen_lags(self) -> None:
        ns = self.run_cell()
        frozen = {name: spec["publication_lag_months"] for name, spec in FROZEN["series"].items()}
        self.assertEqual(len(ns["seen_lags"]), 312)  # type: ignore[arg-type]
        self.assertEqual(len(frozen), 30)
        for lags in ns["seen_lags"]:  # type: ignore[attr-defined]
            self.assertEqual(lags, frozen)

    def test_a_short_exception_record_list_is_rejected(self) -> None:
        self.frozen["invariant9"]["exceptions"].pop()
        with self.assertRaises(AssertionError):
            self.run_cell()

    def test_node_list_missing_a_node_is_rejected(self) -> None:
        node_set = self.frozen["node_set"]
        with self.assertRaises(AssertionError):
            self.run_cell(nodes=[node_set["target"], *node_set["predictors"]][:-1])

    def test_a_shuffled_origin_sequence_is_rejected(self) -> None:
        groups = folds(12)
        groups[1][0], groups[1][1] = groups[1][1], groups[1][0]
        with self.assertRaises(AssertionError):
            self.run_cell(positions=groups)

    def test_the_notebook_imports_the_guard_and_defines_none(self) -> None:
        import ast

        cells = {c.get("id"): "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
                 if c["cell_type"] == "code"}
        imports = [n for n in ast.walk(ast.parse(cells["t341-defs"])) if isinstance(n, ast.ImportFrom)]
        self.assertTrue(any(
            n.module == "abacus_core.model.invariants"
            and "assert_no_overlap_anywhere" in [a.name for a in n.names] for n in imports
        ))
        for cell_id, source in cells.items():
            defined = [n.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)]
            self.assertNotIn("assert_no_overlap_anywhere", defined, cell_id)


if __name__ == "__main__":
    unittest.main()
