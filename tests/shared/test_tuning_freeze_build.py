"""D-P2.1: the freeze command builds a record from a bundle and a selection.

What is checked here and nowhere else:

* a selection that agrees with its bundle becomes a record ``check_freeze`` accepts,
  written to disk and re-readable through ``load_frozen``;
* the two content seals ``check_freeze`` cannot verify move when the evidence moves;
* a smoke freeze id, a selection from another bundle, an expectation without
  manifests, an unapproved head, an unrecorded device, a winner that is not the
  minimum eligible pooled MSE, and a selection that omits an approved cell are each
  refused, by name.

The data is the synthetic provider's and says so in its name: nothing here reads a
canonical history or claims a forecast result.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast
import tempfile
import unittest

from abacus_core.tuning import cli
from abacus_core.tuning.bundle import code_digest, load_bundle, write_bundle
from abacus_core.tuning.freeze import FreezeRecord, check_freeze, load_frozen
from abacus_core.tuning.freeze_build import FreezeBuildError, build_freeze
from abacus_core.tuning.protocol import HORIZONS, Cell, SearchPlan
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.registry import (
    BASELINE_HEAD_ID,
    FORECAST_ALL_BASE_LOSS_WEIGHT,
    BASELINE_NEURAL_ID,
    INITIAL_DF_FLOOR,
    registry_digest,
)

from test_tuning_bundle import PROJECT_ROOT, records_for

COMMIT = "0123456789abcdef0123456789abcdef01234567"
FREEZE_ID = "registered-validation-2026-11"
#: A composite id that decodes to the baseline settings and names its floor.
WINNER = f"C-{BASELINE_HEAD_ID}-{BASELINE_NEURAL_ID}-G{INITIAL_DF_FLOOR}"


def _lambda(supervision: str) -> float:
    return 0.0 if supervision == "cpi_only" else FORECAST_ALL_BASE_LOSS_WEIGHT


def trace(losses: tuple[tuple[str, float], ...] | None = None) -> list[dict[str, object]]:
    rows = ((WINNER, 0.5), ("C-A5-N9-G30", 0.9)) if losses is None else losses
    return [
        {
            "candidate_id": candidate,
            "stage": "initial_profiles",
            "loss": loss,
            "complete": True,
            "eligible": True,
        }
        for candidate, loss in rows
    ]


def selection_for(
    bundle_digest: str,
    *,
    winner: str = WINNER,
    rows: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """A selection document in the shape ``run-validation`` writes, one entry per cell."""
    rows = trace() if rows is None else rows
    return {
        "plan_digest": SearchPlan.baseline().digest,
        "registry_digest": registry_digest(),
        "device": "cpu",
        "bundle": {"content_digest": bundle_digest},
        "selections": [
            {
                "cell_id": Cell(horizon=horizon, supervision=supervision).cell_id,
                "horizon": horizon,
                "supervision": supervision,
                "candidate_id": winner,
                "head_id": BASELINE_HEAD_ID,
                "neural_id": BASELINE_NEURAL_ID,
                "lambda_weight": _lambda(supervision),
                "df_floor": INITIAL_DF_FLOOR,
                "loss": 0.5,
                "trace": rows,
            }
            for horizon in HORIZONS
            for supervision in ("cpi_only", "forecast_all")
        ],
    }


class FreezeBuildTest(unittest.TestCase):
    def setUp(self) -> None:
        synthetic = SyntheticProvider(periods=120, train_months=36, horizons=HORIZONS)
        self.inputs = synthetic.canonical_inputs
        self.records = records_for(self.inputs)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle_path = self.root / "bundle"
        write_bundle(
            self.inputs,
            self.records,
            self.bundle_path,
            code_commit=COMMIT,
            project_root=PROJECT_ROOT,
        )
        self.bundle = load_bundle(self.bundle_path)
        self.expect_path = self.root / "expect.json"
        self.expect_path.write_text(
            json.dumps(
                {
                    "manifests": {
                        "code_digest": code_digest(PROJECT_ROOT),
                        "data_digest": "1" * 64,
                        "backend_digest": "2" * 64,
                        "stationarity_digest": "3" * 64,
                        "overlap_pairs_digest": "4" * 64,
                    }
                }
            ),
            encoding="utf-8",
        )

    def build(self, selection: dict[str, object], freeze_id: str = FREEZE_ID) -> FreezeRecord:
        return build_freeze(
            self.bundle,
            selection,
            cli.expected_context(str(self.expect_path)),
            freeze_id=freeze_id,
        )

    def test_a_matching_selection_becomes_a_freeze_the_gate_accepts(self) -> None:
        record = self.build(selection_for(self.bundle.manifest.content_digest))

        self.assertFalse(record.test_only)
        self.assertTrue(record.complete)
        self.assertRegex(record.freeze_digest, r"^[0-9a-f]{64}$")
        self.assertEqual(len(record.cells), len(HORIZONS) * 2)
        for cell in record.cells:
            self.assertEqual(cell.selected_candidate_id, WINNER)
            self.assertEqual(cell.selected.df_floor, INITIAL_DF_FLOOR)
            self.assertEqual(cell.seeds, (0, 1, 2))
            self.assertTrue(cell.folds)
            self.assertEqual(len(cell.origins.evaluated), len(cell.origins.scored))

    def test_the_written_record_reloads_and_passes_check_freeze(self) -> None:
        out = self.root / "freeze.json"
        selection_path = self.root / "selection.json"
        selection_path.write_text(
            json.dumps(selection_for(self.bundle.manifest.content_digest)), encoding="utf-8"
        )

        code = cli.main(
            [
                "freeze",
                "--inputs",
                str(self.bundle_path),
                "--selection",
                str(selection_path),
                "--expect",
                str(self.expect_path),
                "--out",
                str(out),
                "--freeze-id",
                FREEZE_ID,
            ]
        )

        self.assertEqual(code, 0)
        record = load_frozen(out)
        check = check_freeze(record, cli.expected_context(str(self.expect_path)))
        self.assertTrue(check.ok, check.reasons)

    def test_the_content_seals_move_when_the_evidence_moves(self) -> None:
        first = self.build(selection_for(self.bundle.manifest.content_digest))
        rows = trace(((WINNER, 0.4), ("C-A5-N9-G30", 0.9)))
        second = self.build(selection_for(self.bundle.manifest.content_digest, rows=rows))

        self.assertNotEqual(first.cells[0].results_digest, second.cells[0].results_digest)
        self.assertNotEqual(first.cells[0].evidence_digest, second.cells[0].evidence_digest)
        self.assertNotEqual(first.freeze_digest, second.freeze_digest)

    def test_a_smoke_freeze_id_is_refused(self) -> None:
        with self.assertRaisesRegex(FreezeBuildError, "smoke or test selection"):
            self.build(
                selection_for(self.bundle.manifest.content_digest), freeze_id="synthetic-smoke"
            )

    def test_a_selection_from_another_bundle_is_refused(self) -> None:
        with self.assertRaisesRegex(FreezeBuildError, "different bundle"):
            self.build(selection_for("0" * 64))

    def test_an_expectation_without_manifests_is_refused(self) -> None:
        with self.assertRaisesRegex(FreezeBuildError, "supplies no manifests"):
            build_freeze(
                self.bundle,
                selection_for(self.bundle.manifest.content_digest),
                cli.expected_context(None),
                freeze_id=FREEZE_ID,
            )

    def test_a_winner_that_is_not_the_minimum_is_refused(self) -> None:
        rows = trace(((WINNER, 0.9), ("C-A5-N9-G30", 0.1)))
        with self.assertRaisesRegex(FreezeBuildError, "not the minimum"):
            self.build(selection_for(self.bundle.manifest.content_digest, rows=rows))

    def test_an_unapproved_head_is_refused(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        entries = cast(list[dict[str, object]], selection["selections"])
        entries[0]["head_id"] = "NOT-A-HEAD"
        with self.assertRaisesRegex(FreezeBuildError, "is not approved"):
            self.build(selection)

    def test_a_selection_without_a_device_is_refused(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        selection["device"] = ""
        with self.assertRaisesRegex(FreezeBuildError, "records no device"):
            self.build(selection)

    def test_a_selection_that_omits_a_cell_is_refused_by_check_freeze(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        entries = cast(list[dict[str, object]], selection["selections"])
        selection["selections"] = entries[:-1]
        with self.assertRaisesRegex(FreezeBuildError, "omits approved cells"):
            self.build(selection)


if __name__ == "__main__":
    unittest.main()
