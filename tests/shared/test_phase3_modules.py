"""The Phase 3 definitions live in ``abacus_core.asof_history`` and ``abacus_core.arm1_graph``.

Three things are pinned: the moved functions reproduce the digests the notebook
definitions produced before the move, their source still equals the notebook export's
text while the notebook keeps its own copies, and Invariant 9 refuses a history whose
lag is not the frozen one.
"""
from __future__ import annotations

import ast
import json
import types
import unittest
from pathlib import Path

import pandas as pd

from _phase3_golden import compute_digests
from abacus_core import arm1_graph, asof_history
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.invariants import assert_publication_lags
from abacus_core.tuning.graph import GRAPH_BLOCK_MARKERS

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "phase3_golden.json"
EXPORT = ROOT / "notebook" / "Abacus_Unified_STGNN_FINAL.py"
MODULES = (asof_history, arm1_graph)
ASOF = pd.Timestamp("2020-06-30")


def definitions(path: Path) -> dict[str, list[str]]:
    source = path.read_text(encoding="utf-8")
    found: dict[str, list[str]] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        found.setdefault(name, []).append(ast.get_source_segment(source, node) or "")
    return found


def monthly_events(last_month: str) -> pd.DataFrame:
    ends = pd.date_range("2019-01-31", pd.Period(last_month, "M").to_timestamp("M"), freq="ME")
    return pd.DataFrame({
        "series": "S", "period_start": ends, "period_end": ends, "known_at": ends,
        "value": 1.0, "version": "1", "state": "finite",
    })


def policy(lag: int) -> dict[str, object]:
    return {
        "native_cadence": "M", "mode": "passthrough", "period_policy": "month_end_sample",
        "cross_month_week": "end_date", "L_s": lag, "vintage_class": "GREEN",
    }


class GoldenDigestTests(unittest.TestCase):
    def test_modules_reproduce_the_digests_recorded_from_the_notebook_definitions(self) -> None:
        api = types.SimpleNamespace(**{k: v for module in MODULES for k, v in vars(module).items()})
        recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(compute_digests(api, ROOT), recorded)


class NotebookParityTests(unittest.TestCase):
    def test_every_moved_definition_is_the_notebook_text(self) -> None:
        notebook = definitions(EXPORT)
        for module in MODULES:
            moved = definitions(Path(str(module.__file__)))
            self.assertTrue(moved)
            for name, segments in moved.items():
                with self.subTest(module=module.__name__, name=name):
                    self.assertEqual(len(segments), 1)
                    self.assertIn(segments[0], notebook.get(name, []))

    def test_every_graph_marker_names_exactly_one_line_of_the_module(self) -> None:
        lines = Path(str(arm1_graph.__file__)).read_text(encoding="utf-8").splitlines()
        for block in GRAPH_BLOCK_MARKERS:
            hits = [line for line in lines if (line == block.marker if block.kind == "constant" else line.startswith(block.marker))]
            with self.subTest(name=block.name):
                self.assertEqual(len(hits), 1)


class Invariant9Tests(unittest.TestCase):
    def test_truncate_to_lag_drops_months_past_the_last_visible_one(self) -> None:
        for lag, last_visible in ((2, "2020-04"), (1, "2020-05")):
            monthly = pd.DataFrame({
                "ref_month": pd.period_range("2020-01", "2020-06", freq="M"),
                "value": 1.0,
            })
            with self.subTest(lag=lag):
                kept = asof_history.truncate_to_lag(monthly, ASOF, lag)
                self.assertEqual(kept["ref_month"].max(), pd.Period(last_visible, "M"))
                self.assertEqual(len(kept), len(monthly) - lag)

    def history(self, lags: dict[str, int]) -> pd.DataFrame:
        events = {series: monthly_events("2020-06") for series in lags}
        wide, _flags = asof_history.monthly_history_asof(
            events, ASOF, {s: policy(lag) for s, lag in lags.items()},
            {s: "1990-01-01" for s in lags}, fallback=True,
        )
        return wide.loc[: ASOF.to_period("M")]

    def test_histories_built_with_the_frozen_lags_pass(self) -> None:
        frozen = {"A": 2, "B": 2}
        self.assertEqual(assert_publication_lags(self.history(frozen), ASOF, frozen, {}), frozenset())

    def test_a_series_whose_lag_is_shorter_than_frozen_is_a_look_ahead(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "Look-ahead"):
            assert_publication_lags(self.history({"A": 2, "B": 1}), ASOF, {"A": 2, "B": 2}, {})

    def test_a_series_whose_lag_is_longer_than_frozen_needs_a_frozen_record(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "frozen record"):
            assert_publication_lags(self.history({"A": 2, "B": 3}), ASOF, {"A": 2, "B": 2}, {})


if __name__ == "__main__":
    unittest.main()
