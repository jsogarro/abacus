"""Tests for change c: the persisted benchmark selection trace."""
import unittest

import pandas as pd

from abacus_core.benchmarks.tuning import (
    TRACE_COLUMNS,
    CandidateTraceRow,
    SelectionResult,
    selection_trace_frame,
)


def result(family="sarima", h=6, winner="S2", rows=None):
    rows = rows or (
        CandidateTraceRow("S1", True, "", 10, 10, 0.30),
        CandidateTraceRow("S2", True, "", 10, 10, 0.25),
        CandidateTraceRow("S3", False, "scored 7/10 required rows", 10, 7, 0.40),
    )
    return SelectionResult(family=family, h=h, selected_candidate_id=winner, pooled_mse=0.25, trace=tuple(rows))


class SelectionTraceFrameTests(unittest.TestCase):
    def test_the_columns_are_exactly_the_registered_ones(self):
        frame = selection_trace_frame({("sarima", 6): result()})
        self.assertEqual(tuple(frame.columns), TRACE_COLUMNS)

    def test_one_row_per_candidate_with_exactly_one_selected(self):
        frame = selection_trace_frame({("sarima", 6): result()})
        self.assertEqual(len(frame), 3)
        self.assertEqual(int(frame["selected"].sum()), 1)
        self.assertEqual(frame.loc[frame["selected"], "candidate_id"].tolist(), ["S2"])

    def test_the_loser_and_the_ineligible_candidate_are_recorded(self):
        """The point of the frame: the reason a candidate lost survives the run."""
        frame = selection_trace_frame({("sarima", 6): result()}).set_index("candidate_id")
        self.assertEqual(frame.loc["S1", "pooled_mse"], 0.30)
        self.assertFalse(bool(frame.loc["S3", "eligible"]))
        self.assertEqual(frame.loc["S3", "reason"], "scored 7/10 required rows")
        self.assertEqual(frame.loc["S3", "n_scored"], 7)

    def test_the_fallback_folds_reach_the_frame(self):
        """Amendment 4 registers the airline substitution as labelled, so the ids are a column."""
        frame = selection_trace_frame({("sarima", 6): result(rows=(
            CandidateTraceRow("S1", True, "", 10, 10, 0.30),
            CandidateTraceRow("S2", True, "", 10, 10, 0.25, fallback_folds=(4, 9)),
        ))}).set_index("candidate_id")
        self.assertEqual(int(frame.loc["S1", "n_fallback"]), 0)
        self.assertEqual(frame.loc["S1", "fallback_folds"], "")
        self.assertEqual(int(frame.loc["S2", "n_fallback"]), 2)
        self.assertEqual(frame.loc["S2", "fallback_folds"], "4;9")

    def test_two_selected_rows_are_refused(self):
        """`chosen != 1`: a trace naming the winner twice is not a selection."""
        bad = SelectionResult(
            family="sarima", h=6, selected_candidate_id="S2", pooled_mse=0.25,
            trace=(
                CandidateTraceRow("S2", True, "", 10, 10, 0.25),
                CandidateTraceRow("S2", True, "", 10, 10, 0.25),
            ),
        )
        with self.assertRaisesRegex(ValueError, "expected exactly one selected row, found 2"):
            selection_trace_frame({("sarima", 6): bad})

    def test_no_selected_row_is_refused(self):
        """`chosen != 1`: a winner the trace does not name is not a selection."""
        bad = SelectionResult(
            family="sarima", h=6, selected_candidate_id="S9", pooled_mse=0.25,
            trace=(CandidateTraceRow("S2", True, "", 10, 10, 0.25),),
        )
        with self.assertRaisesRegex(ValueError, "expected exactly one selected row, found 0"):
            selection_trace_frame({("sarima", 6): bad})

    def test_rows_are_sorted_by_family_horizon_then_candidate(self):
        frame = selection_trace_frame({
            ("xgboost", 1): result("xgboost", 1),
            ("bridge", 6): result("bridge", 6, "B1", (
                CandidateTraceRow("B2", True, "", 4, 4, 0.2),
                CandidateTraceRow("B1", True, "", 4, 4, 0.1),
            )),
        })
        self.assertEqual(frame["family"].tolist(), ["bridge", "bridge", "xgboost", "xgboost", "xgboost"])
        self.assertEqual(frame["candidate_id"].tolist()[:2], ["B1", "B2"])

    def test_an_empty_mapping_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no selection results"):
            selection_trace_frame({})

    def test_a_selected_candidate_that_is_not_eligible_is_refused(self):
        bad = result(rows=(
            CandidateTraceRow("S1", False, "scored 1/10 required rows", 10, 1, 0.2),
            CandidateTraceRow("S2", True, "", 10, 10, 0.3),
        ), winner="S1")
        with self.assertRaisesRegex(ValueError, "not eligible"):
            selection_trace_frame({("sarima", 6): bad})

    def test_a_non_finite_pooled_mse_on_an_eligible_row_is_refused(self):
        bad = result(rows=(
            CandidateTraceRow("S1", True, "", 10, 10, float("nan")),
            CandidateTraceRow("S2", True, "", 10, 10, 0.3),
        ))
        with self.assertRaisesRegex(ValueError, "non-finite pooled MSE"):
            selection_trace_frame({("sarima", 6): bad})

    def test_the_frame_round_trips_through_csv(self):
        import io

        frame = selection_trace_frame({("sarima", 6): result()})
        buffer = io.StringIO()
        frame.to_csv(buffer, index=False)
        buffer.seek(0)
        again = pd.read_csv(buffer)
        self.assertEqual(list(again.columns), list(TRACE_COLUMNS))
        self.assertEqual(again["candidate_id"].tolist(), frame["candidate_id"].tolist())


if __name__ == "__main__":
    unittest.main()
