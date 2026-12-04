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

import hashlib
import io
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import cast
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from abacus_core.tuning import cli, search
from abacus_core.tuning.bundle import code_digest, load_bundle, write_bundle
from abacus_core.tuning.candidate_ids import profile_lambda
from abacus_core.tuning.freeze import (
    BenchmarkFreeze,
    FreezeRecord,
    MaseReference,
    check_freeze,
    load_frozen,
    require_frozen,
    write_freeze,
)
from abacus_core.tuning import freeze_build
from abacus_core.tuning.freeze_build import (
    SELECTION_SEAL_FIELD,
    FreezeBuildError,
    build_freeze,
    selection_seal,
    write_selection_receipt,
)
from abacus_core.tuning.protocol import HORIZONS, Cell, SearchPlan
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.search import (
    CandidateSettings,
    CandidateTrace,
    StagedCellSelection,
    StagedSearchRun,
)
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
STARTED = "2026-01-01T00:00:00Z"
#: A composite id that decodes to the baseline settings and names its floor.
WINNER = f"C-{BASELINE_HEAD_ID}-{BASELINE_NEURAL_ID}-G{INITIAL_DF_FLOOR}"
MASE = MaseReference(
    reference_id="matched_random_walk_in_sample",
    scale_rule="mean_absolute_error_matched_horizon_random_walk_training_window",
    sample_start="2000-01",
    sample_end="2009-12",
    digest="5" * 64,
)


def resign(document: dict[str, object]) -> dict[str, object]:
    """Recompute the seal after an edit, the way a hand-editor who knows the seal would.

    The seal is what makes a one-word edit to ``device`` detectable; a test that wants to
    exercise a *later* refusal has to re-sign, or it proves only that the seal works.
    """
    document[SELECTION_SEAL_FIELD] = selection_seal(document)
    return document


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
    """A selection document in the shape ``run-validation`` writes, one entry per cell.

    It carries ``run-validation``'s own seal, so a test that wants to prove the seal works
    has to recompute it after editing, exactly as a hand-editor would.
    """
    rows = trace() if rows is None else rows
    document: dict[str, object] = {
        "plan_digest": SearchPlan.baseline().digest,
        "registry_digest": registry_digest(),
        "device": "cuda",
        "started_at_utc": STARTED,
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
    document[SELECTION_SEAL_FIELD] = selection_seal(document)
    return document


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
        self.mase_path = self.root / "mase.json"
        self.mase_path.write_text(
            json.dumps(
                {
                    "reference_id": MASE.reference_id,
                    "scale_rule": MASE.scale_rule,
                    "sample_start": MASE.sample_start,
                    "sample_end": MASE.sample_end,
                    "digest": MASE.digest,
                }
            ),
            encoding="utf-8",
        )
        self.benchmark_path = self.root / "benchmarks.json"
        self.benchmark_path.write_text(
            json.dumps(
                [
                    {
                        "benchmark_id": "sarima",
                        "horizon": 1,
                        "status": "not_evaluated",
                        "candidate_id": None,
                        "detail": "the benchmark harness has not been run",
                        "results_digest": None,
                    }
                ]
            ),
            encoding="utf-8",
        )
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

    def stored_selection(self, document: dict[str, object], name: str = "selection.json") -> Path:
        # Each validation run needs a fresh receipt without replacing earlier evidence.
        path = Path(tempfile.mkdtemp(dir=self.root)) / name
        path.write_bytes((json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        write_selection_receipt(path, str(document["started_at_utc"]))
        return path

    def build(
        self,
        selection: dict[str, object],
        freeze_id: str = FREEZE_ID,
        mase_reference: MaseReference = MASE,
        benchmarks: tuple[BenchmarkFreeze, ...] = (),
        allow_cpu: bool = True,
    ) -> FreezeRecord:
        return build_freeze(
            self.bundle,
            selection,
            cli.expected_context(str(self.expect_path)),
            freeze_id=freeze_id,
            mase_reference=mase_reference,
            benchmarks=benchmarks,
            allow_unregistered_device=allow_cpu,
            selection_path=self.stored_selection(selection),
        )

    def test_a_matching_selection_becomes_a_freeze_the_gate_accepts(self) -> None:
        # DU-008 makes the registered validation run CUDA-only, so the success case is a
        # CUDA selection with no override.  The CPU development path has its own tests.
        record = self.build(selection_for(self.bundle.manifest.content_digest), allow_cpu=False)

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

    def test_check_freeze_with_inputs_compares_the_graph_digests(self) -> None:
        """D-092: the freeze's graph digests mean nothing unless they are the bundle's."""
        out = self.root / "graph-check-freeze.json"
        record = self.build(selection_for(self.bundle.manifest.content_digest), allow_cpu=False)
        out.write_text(
            json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli.main(
                [
                    "check-freeze",
                    str(out),
                    "--expect",
                    str(self.expect_path),
                    "--inputs",
                    str(self.bundle_path),
                ]
            )
        self.assertEqual(code, 0, buffer.getvalue())
        self.assertIn("graph check: PASS", buffer.getvalue())

        # A freeze whose recorded graph digest is not the bundle's must be refused.  The
        # record is re-written so its own freeze_digest is valid: the graph check is what
        # has to fail, not the tamper check that runs before it.
        cells = list(record.cells)
        cells[0] = replace(cells[0], graph=replace(cells[0].graph, final_digest="0" * 64))
        out.unlink()
        write_freeze(replace(record, cells=tuple(cells)), out)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli.main(
                [
                    "check-freeze",
                    str(out),
                    "--expect",
                    str(self.expect_path),
                    "--inputs",
                    str(self.bundle_path),
                ]
            )
        self.assertEqual(code, 1, buffer.getvalue())
        self.assertIn("graph check: FAIL", buffer.getvalue())

    def test_the_written_record_reloads_and_passes_check_freeze(self) -> None:
        out = self.root / "freeze.json"
        document = selection_for(self.bundle.manifest.content_digest)
        selection_path = self.stored_selection(document)

        code = cli.main(
            [
                "freeze",
                "--inputs",
                str(self.bundle_path),
                "--selection",
                str(selection_path),
                "--expect",
                str(self.expect_path),
                "--mase-reference",
                str(self.mase_path),
                "--benchmark-status",
                str(self.benchmark_path),
                "--out",
                str(out),
                "--freeze-id",
                FREEZE_ID,
                "--allow-cpu-selection",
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

    def test_a_cpu_selection_is_refused_by_default(self) -> None:
        """DU-008 makes the registered validation run CUDA-only and a freeze has no device
        field, so a CPU selection must not become a freeze that authorises the OOS run."""
        cpu = selection_for(self.bundle.manifest.content_digest)
        cpu["device"] = "cpu"
        resign(cpu)
        with self.assertRaisesRegex(FreezeBuildError, "CUDA-only"):
            build_freeze(
                self.bundle,
                cpu,
                cli.expected_context(str(self.expect_path)),
                freeze_id=FREEZE_ID,
                mase_reference=MASE,
                selection_path=self.stored_selection(cpu),
            )

    def test_a_cpu_selection_is_allowed_when_the_caller_says_so(self) -> None:
        record = build_freeze(
            self.bundle,
            selection_for(self.bundle.manifest.content_digest),
            cli.expected_context(str(self.expect_path)),
            freeze_id=FREEZE_ID,
            mase_reference=MASE,
            allow_unregistered_device=True,
            selection_path=self.stored_selection(selection_for(self.bundle.manifest.content_digest)),
        )
        self.assertTrue(record.test_only)

    def test_a_development_freeze_is_refused_by_the_oos_gate(self) -> None:
        """The label has to survive the file, not only the in-memory record."""
        out = self.root / "dev-freeze.json"
        document = selection_for(self.bundle.manifest.content_digest)
        document["device"] = "cpu"
        resign(document)
        selection_path = self.stored_selection(document, "dev-selection.json")

        code = cli.main([
            "freeze",
            "--inputs", str(self.bundle_path),
            "--selection", str(selection_path),
            "--expect", str(self.expect_path),
            "--mase-reference", str(self.mase_path),
            "--benchmark-status", str(self.benchmark_path),
            "--out", str(out),
            "--freeze-id", FREEZE_ID,
            "--allow-cpu-selection",
        ])
        self.assertEqual(code, 0)

        reloaded = load_frozen(out)
        self.assertTrue(reloaded.test_only)
        with self.assertRaises(Exception):
            require_frozen(reloaded, cli.expected_context(str(self.expect_path)))

    # --- a real staged-search trace -------------------------------------

    def test_a_head_screen_row_does_not_win_the_freeze(self) -> None:
        """The search excludes `H-A*` rows from selection, so the freeze must too."""
        rows = [
            {"candidate_id": "H-A1", "stage": "head_screen", "loss": 0.10,
             "complete": True, "eligible": False},
            {"candidate_id": WINNER, "stage": "initial_profiles", "loss": 0.50,
             "complete": True, "eligible": True},
        ]
        record = self.build(
            selection_for(self.bundle.manifest.content_digest, rows=rows), allow_cpu=False
        )
        for cell in record.cells:
            self.assertEqual(cell.selected_candidate_id, WINNER)
            self.assertNotIn("H-A1", cell.candidate_ids)

    def test_a_trace_row_without_eligibility_is_refused(self) -> None:
        """Treating a head-screen row as eligible is what produced a wrong winner."""
        rows = [
            {"candidate_id": WINNER, "stage": "initial_profiles", "loss": 0.50, "complete": True},
        ]
        with self.assertRaisesRegex(FreezeBuildError, "records no eligibility"):
            self.build(
                selection_for(self.bundle.manifest.content_digest, rows=rows), allow_cpu=False
            )

    def test_an_incomplete_candidate_does_not_block_the_freeze(self) -> None:
        """`null` is the canonical unavailable loss; it must seal, not raise."""
        rows = [
            {"candidate_id": "C-A4-N9-G30", "stage": "initial_profiles", "loss": 0.50,
             "complete": True, "eligible": True},
            {"candidate_id": "I-N1", "stage": "initial_profiles", "loss": None,
             "complete": False, "eligible": False},
        ]
        record = self.build(
            selection_for(self.bundle.manifest.content_digest, rows=rows), allow_cpu=False
        )
        self.assertTrue(record.complete)
        for cell in record.cells:
            self.assertEqual(cell.selected_candidate_id, WINNER)

    def test_a_complete_row_without_a_loss_is_refused(self) -> None:
        rows = [
            {"candidate_id": WINNER, "stage": "initial_profiles", "loss": None,
             "complete": True, "eligible": True},
        ]
        with self.assertRaisesRegex(FreezeBuildError, "carries no loss"):
            self.build(
                selection_for(self.bundle.manifest.content_digest, rows=rows), allow_cpu=False
            )

    def test_a_forecast_all_addition_freezes_at_its_base_row(self) -> None:
        """`F13`-`F18` are `N` rows at another lambda; the search selects them by `F` id."""
        document = selection_for(self.bundle.manifest.content_digest)
        for entry in document["selections"]:
            if entry["supervision"] == "forecast_all":
                entry["candidate_id"] = "C-A4-F13-G30"
                entry["neural_id"] = "F13"
                entry["lambda_weight"] = 0.1
                entry["trace"] = [
                    {"candidate_id": "C-A4-F13-G30", "stage": "cross_block", "loss": 0.40,
                     "complete": True, "eligible": True},
                ]
        resign(document)
        record = build_freeze(
            self.bundle, document, cli.expected_context(str(self.expect_path)),
            freeze_id=FREEZE_ID, mase_reference=MASE,
            selection_path=self.stored_selection(document),
        )
        forecast_all = [cell for cell in record.cells if cell.cell.supervision == "forecast_all"]
        self.assertEqual(len(forecast_all), len(HORIZONS))
        for cell in forecast_all:
            self.assertEqual(cell.selected.neural.candidate_id, "N7")
            self.assertEqual(cell.selected.lambda_weight, 0.1)

    def test_a_lambda_that_does_not_match_the_neural_row_is_refused(self) -> None:
        document = selection_for(self.bundle.manifest.content_digest)
        for entry in document["selections"]:
            if entry["supervision"] == "forecast_all":
                entry["neural_id"] = "F13"
                entry["lambda_weight"] = 0.5        # F13 is the lambda 0.1 row
        resign(document)
        with self.assertRaisesRegex(FreezeBuildError, "is evaluated at lambda"):
            build_freeze(
                self.bundle, document, cli.expected_context(str(self.expect_path)),
                freeze_id=FREEZE_ID, mase_reference=MASE,
                selection_path=self.stored_selection(document),
            )

    def test_a_forecast_all_addition_in_a_cpi_only_cell_is_refused(self) -> None:
        document = selection_for(self.bundle.manifest.content_digest)
        for entry in document["selections"]:
            if entry["supervision"] == "cpi_only":
                entry["neural_id"] = "F13"
        resign(document)
        with self.assertRaisesRegex(FreezeBuildError, "forecast-all arm only"):
            build_freeze(
                self.bundle, document, cli.expected_context(str(self.expect_path)),
                freeze_id=FREEZE_ID, mase_reference=MASE,
                selection_path=self.stored_selection(document),
            )

    def test_the_scored_origins_are_the_trimmed_subset(self) -> None:
        record = self.build(selection_for(self.bundle.manifest.content_digest), allow_cpu=True)
        for cell in record.cells:
            self.assertLessEqual(len(cell.origins.scored), len(cell.origins.evaluated))
            self.assertGreater(len(cell.origins.scored), 0)

    def test_the_folds_and_origins_describe_the_trimmed_scope(self) -> None:
        """The 6a.EXE validation matrix enumerates the trimmed folds, so the freeze must too.

        A freeze naming fold 39 would authorise a spec the matrix refuses, and
        ``check_freeze`` ties ``origins.evaluated`` to ``len(folds) * origins_per_fold``
        when a geometry block is supplied, so the three move together or not at all.
        """
        record = self.build(selection_for(self.bundle.manifest.content_digest), allow_cpu=True)
        windows = {
            (horizon, window.fold_id): window
            for horizon, folds in self.bundle.inputs.folds.items()
            for window in folds
        }
        for cell in record.cells:
            self.assertTrue(cell.folds)
            self.assertEqual(list(cell.folds), sorted(cell.folds))
            expected = sum(
                len(windows[(cell.cell.horizon, fold_id)].test_positions) for fold_id in cell.folds
            )
            self.assertEqual(len(cell.origins.evaluated), expected)
            self.assertEqual(len(cell.origins.expected), expected)
            self.assertTrue(set(cell.origins.scored) <= set(range(expected)))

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
            document = selection_for(self.bundle.manifest.content_digest)
            build_freeze(
                self.bundle,
                document,
                cli.expected_context(None),
                freeze_id=FREEZE_ID,
                mase_reference=MASE,
                allow_unregistered_device=True,
                selection_path=self.stored_selection(document),
            )

    def test_a_winner_that_is_not_the_minimum_is_refused(self) -> None:
        rows = trace(((WINNER, 0.9), ("C-A5-N9-G30", 0.1)))
        with self.assertRaisesRegex(FreezeBuildError, "not the minimum"):
            self.build(selection_for(self.bundle.manifest.content_digest, rows=rows))

    def test_an_unapproved_head_is_refused(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        entries = cast(list[dict[str, object]], selection["selections"])
        entries[0]["head_id"] = "NOT-A-HEAD"
        resign(selection)
        with self.assertRaisesRegex(FreezeBuildError, "is not approved"):
            self.build(selection)

    def test_a_selection_without_a_device_is_refused(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        selection["device"] = ""
        resign(selection)
        with self.assertRaisesRegex(FreezeBuildError, "records no device"):
            self.build(selection)

    def test_a_selection_from_another_plan_or_registry_is_refused(self) -> None:
        """The freeze records the running tree's plan and registry, so a selection made under
        another tree's would be frozen under identifiers it was never searched with."""
        for field in ("plan_digest", "registry_digest"):
            with self.subTest(field=field):
                selection = selection_for(self.bundle.manifest.content_digest)
                recorded = selection[field]
                selection[field] = "0" * 64
                resign(selection)
                with self.assertRaisesRegex(FreezeBuildError, field) as caught:
                    self.build(selection)
                self.assertIn(str(recorded), str(caught.exception))
                self.assertIn("0" * 64, str(caught.exception))

    def test_a_selection_that_omits_a_cell_is_refused_by_check_freeze(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        entries = cast(list[dict[str, object]], selection["selections"])
        selection["selections"] = entries[:-1]
        resign(selection)
        with self.assertRaisesRegex(FreezeBuildError, "omits approved cells"):
            self.build(selection)

    def test_a_selection_edited_after_it_was_written_is_refused(self) -> None:
        """The seal is what makes a one-word edit to `device` detectable."""
        selection = selection_for(self.bundle.manifest.content_digest)
        selection["device"] = "cpu"
        with self.assertRaisesRegex(FreezeBuildError, "altered after run-validation wrote it"):
            self.build(selection)

    def test_a_selection_without_a_seal_is_refused(self) -> None:
        selection = selection_for(self.bundle.manifest.content_digest)
        selection.pop(SELECTION_SEAL_FIELD)
        with self.assertRaisesRegex(FreezeBuildError, "carries no seal"):
            self.build(selection)

    def test_the_freeze_records_the_selection_file_its_receipt_names(self) -> None:
        document = selection_for(self.bundle.manifest.content_digest)
        path = self.stored_selection(document, "pinned.json")
        record = build_freeze(
            self.bundle,
            document,
            cli.expected_context(str(self.expect_path)),
            freeze_id=FREEZE_ID,
            mase_reference=MASE,
            selection_path=path,
        )
        self.assertEqual(record.selection_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(record.selection_started_at_utc, STARTED)

    def test_a_selection_file_replaced_after_its_receipt_is_refused(self) -> None:
        document = selection_for(self.bundle.manifest.content_digest)
        path = self.stored_selection(document, "swapped.json")
        path.write_bytes(b"{}\n")
        with self.assertRaisesRegex(FreezeBuildError, "does not match its receipt"):
            build_freeze(
                self.bundle,
                document,
                cli.expected_context(str(self.expect_path)),
                freeze_id=FREEZE_ID,
                mase_reference=MASE,
                selection_path=path,
            )

    def test_a_missing_receipt_is_refused(self) -> None:
        document = selection_for(self.bundle.manifest.content_digest)
        path = self.root / "bare.json"
        path.write_bytes((json.dumps(document) + "\n").encode("utf-8"))
        with self.assertRaisesRegex(FreezeBuildError, "receipt"):
            build_freeze(
                self.bundle,
                document,
                cli.expected_context(str(self.expect_path)),
                freeze_id=FREEZE_ID,
                mase_reference=MASE,
                selection_path=path,
            )

    def test_a_later_validation_time_is_a_different_freeze(self) -> None:
        first = self.build(selection_for(self.bundle.manifest.content_digest), allow_cpu=False)
        later = selection_for(self.bundle.manifest.content_digest)
        later["started_at_utc"] = "2026-06-01T00:00:00Z"
        resign(later)
        second = self.build(later, allow_cpu=False)
        self.assertEqual(second.selection_started_at_utc, "2026-06-01T00:00:00Z")
        self.assertNotEqual(first.selection_sha256, second.selection_sha256)
        self.assertNotEqual(first.freeze_digest, second.freeze_digest)

    def test_a_freeze_refuses_a_different_selection_than_the_file(self) -> None:
        pinned = selection_for(self.bundle.manifest.content_digest)
        path = self.stored_selection(pinned, "pinned-file.json")
        other = selection_for(self.bundle.manifest.content_digest)
        other["started_at_utc"] = "2026-06-01T00:00:00Z"
        resign(other)
        with self.assertRaisesRegex(FreezeBuildError, "is not the file"):
            build_freeze(
                self.bundle,
                other,
                cli.expected_context(str(self.expect_path)),
                freeze_id=FREEZE_ID,
                mase_reference=MASE,
                selection_path=path,
            )

    def test_a_mase_reference_that_is_not_the_approved_one_is_refused(self) -> None:
        wrong = MaseReference(
            reference_id="something_else",
            scale_rule=MASE.scale_rule,
            sample_start=MASE.sample_start,
            sample_end=MASE.sample_end,
            digest=MASE.digest,
        )
        with self.assertRaisesRegex(FreezeBuildError, "is not the approved"):
            self.build(selection_for(self.bundle.manifest.content_digest), mase_reference=wrong)

    def test_the_operator_s_mase_reference_is_recorded_verbatim(self) -> None:
        record = self.build(selection_for(self.bundle.manifest.content_digest))
        for cell in record.cells:
            self.assertEqual(cell.mase_reference, MASE)

    def test_benchmark_rows_are_carried_into_the_record(self) -> None:
        rows = (
            BenchmarkFreeze(
                benchmark_id="sarima",
                horizon=1,
                status="not_evaluated",
                candidate_id=None,
                detail="the benchmark harness has not been run",
                results_digest=None,
            ),
        )
        record = self.build(
            selection_for(self.bundle.manifest.content_digest), benchmarks=rows
        )
        self.assertEqual(record.benchmarks, rows)

    def test_the_command_writes_the_benchmark_rows_it_was_given(self) -> None:
        out = self.root / "freeze-with-benchmarks.json"
        selection_path = self.stored_selection(selection_for(self.bundle.manifest.content_digest))

        code = cli.main(
            [
                "freeze",
                "--inputs",
                str(self.bundle_path),
                "--selection",
                str(selection_path),
                "--expect",
                str(self.expect_path),
                "--mase-reference",
                str(self.mase_path),
                "--benchmark-status",
                str(self.benchmark_path),
                "--out",
                str(out),
                "--freeze-id",
                FREEZE_ID,
                "--allow-cpu-selection",
            ]
        )

        self.assertEqual(code, 0)
        record = load_frozen(out)
        self.assertEqual(len(record.benchmarks), 1)
        self.assertEqual(record.benchmarks[0].benchmark_id, "sarima")
        self.assertEqual(record.benchmarks[0].status, "not_evaluated")

    def test_a_run_validation_selection_round_trips_through_the_cli(self) -> None:
        """The document ``run-validation`` writes is the document ``freeze`` can read.

        One run carries the three trace shapes that used to break the reconstruction
        at once: an ineligible head-screen row whose loss beats the winner, an
        incomplete pipeline row whose loss is null and which search marks ineligible,
        and a forecast-all winner recorded by its ``F`` id.  So the CLI's own writer,
        the id resolution, the eligibility rule and the null loss are exercised
        together rather than one at a time.
        """
        forecast_all_winner = f"C-{BASELINE_HEAD_ID}-F13-G15"
        selections = []
        for horizon in HORIZONS:
            for supervision in ("cpi_only", "forecast_all"):
                forecast_all = supervision == "forecast_all"
                winner = forecast_all_winner if forecast_all else WINNER
                selections.append(
                    StagedCellSelection(
                        cell=Cell(horizon=horizon, supervision=supervision),
                        candidate_id=winner,
                        settings=CandidateSettings(
                            candidate_id=winner,
                            stage="initial_profiles",
                            head_id=BASELINE_HEAD_ID,
                            neural_id="F13" if forecast_all else BASELINE_NEURAL_ID,
                            base_neural_id="N7" if forecast_all else None,
                            lambda_weight=(
                                profile_lambda("F13", "forecast_all") if forecast_all else 0.0
                            ),
                            df_floor=15 if forecast_all else INITIAL_DF_FLOOR,
                        ),
                        loss=0.5,
                        retained_heads=(BASELINE_HEAD_ID,),
                        retained_profiles=(BASELINE_NEURAL_ID,),
                        trace=(
                            CandidateTrace(
                                candidate_id="H-A1",
                                stage="head_screen",
                                loss=0.01,
                                complete=True,
                                eligible=False,
                            ),
                            CandidateTrace(
                                candidate_id="I-N1",
                                stage="initial_profiles",
                                loss=math.inf,
                                complete=False,
                                eligible=False,
                            ),
                            CandidateTrace(
                                candidate_id=winner,
                                stage="initial_profiles",
                                loss=0.5,
                                complete=True,
                                eligible=True,
                            ),
                            CandidateTrace(
                                candidate_id="C-A5-N9-G30",
                                stage="initial_profiles",
                                loss=0.9,
                                complete=True,
                                eligible=True,
                            ),
                        ),
                    )
                )
        run = StagedSearchRun(
            plan_digest=SearchPlan.baseline().digest,
            registry_digest=registry_digest(),
            stages=(),
            head_screen_evaluations=len(HORIZONS),
            stage_outcomes=(),
            selections=tuple(selections),
        )

        selection_path = self.root / "round-trip-selection.json"
        out = self.root / "round-trip-freeze.json"
        with mock.patch.object(search, "run_staged_search", return_value=run):
            with redirect_stdout(io.StringIO()):
                written = cli.main(
                    [
                        "run-validation",
                        "--inputs",
                        str(self.bundle_path),
                        "--device",
                        "cpu",
                        "--output",
                        str(selection_path),
                    ]
                )
        self.assertEqual(written, 0)

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            frozen = cli.main(
                [
                    "freeze",
                    "--inputs",
                    str(self.bundle_path),
                    "--selection",
                    str(selection_path),
                    "--expect",
                    str(self.expect_path),
                    "--mase-reference",
                    str(self.mase_path),
                    "--benchmark-status",
                    str(self.benchmark_path),
                    "--out",
                    str(out),
                    "--freeze-id",
                    FREEZE_ID,
                    "--allow-cpu-selection",
                ]
            )
        self.assertEqual(frozen, 0, buffer.getvalue())

        record = load_frozen(out)
        raw = selection_path.read_bytes()
        self.assertEqual(record.selection_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(record.selection_started_at_utc, json.loads(raw)["started_at_utc"])
        receipt = (self.root / f"{selection_path.name}.sha256").read_text(encoding="ascii")
        self.assertEqual(receipt, f"{record.selection_sha256}  {record.selection_started_at_utc}\n")
        # The selection ran on CPU, so the record is a development freeze.
        self.assertTrue(record.test_only)
        by_cell = {cell_freeze.cell.cell_id: cell_freeze for cell_freeze in record.cells}
        for horizon in HORIZONS:
            cpi_only = by_cell[Cell(horizon=horizon, supervision="cpi_only").cell_id]
            forecast_all = by_cell[Cell(horizon=horizon, supervision="forecast_all").cell_id]
            self.assertEqual(cpi_only.selected_candidate_id, WINNER)
            self.assertEqual(cpi_only.selected.neural.candidate_id, BASELINE_NEURAL_ID)
            self.assertEqual(forecast_all.selected_candidate_id, forecast_all_winner)
            # The F id resolves to its base row, at the lambda the F row implies.
            self.assertEqual(forecast_all.selected.neural.candidate_id, "N7")
            self.assertEqual(forecast_all.selected.lambda_weight, 0.1)
            # Both ineligible rows stay in the selection trace and out of the frozen
            # union: the head screen never competes, and search marks an incomplete
            # pipeline row ineligible too. Neither reaches the candidate ids or the digests.
            self.assertNotIn("H-A1", forecast_all.candidate_ids)
            self.assertNotIn("I-N1", forecast_all.candidate_ids)

        # The written trace still carries both, so the evidence survives the round trip
        # even where the frozen union has no place for it.
        document = json.loads(selection_path.read_text(encoding="utf-8"))
        forecast_all_entry = next(
            entry for entry in document["selections"] if entry["supervision"] == "forecast_all"
        )
        rows = {row["candidate_id"]: row for row in forecast_all_entry["trace"]}
        self.assertFalse(rows["H-A1"]["eligible"])
        self.assertIsNone(rows["I-N1"]["loss"])
        self.assertFalse(rows["I-N1"]["complete"])
        self.assertFalse(rows["I-N1"]["eligible"])


class FreezeInputWriterTests(unittest.TestCase):
    """G2-2 ref 43: writers for the freeze CLI's three inputs. Fixture assembly only."""

    DIGEST: Final[str] = "a" * 64

    def test_approved_mase_reference_uses_the_registered_constants(self) -> None:
        record = freeze_build.approved_mase_reference(digest=self.DIGEST)
        self.assertEqual(record.reference_id, freeze_build.MASE_REFERENCE_ID)
        self.assertEqual(record.scale_rule, freeze_build.MASE_SCALE_RULE)
        self.assertEqual(
            record.scale_rule,
            "mean_absolute_error_matched_horizon_random_walk_training_window",
        )
        self.assertEqual(record.sample_start, "2000-01")
        self.assertEqual(record.sample_end, "2009-12")
        self.assertEqual(record.digest, self.DIGEST)
        with self.assertRaisesRegex(freeze_build.FreezeBuildError, "SHA-256"):
            freeze_build.approved_mase_reference(digest="not-a-digest")

    def test_assemble_expect_refuses_a_partial_manifests_block(self) -> None:
        with self.assertRaisesRegex(freeze_build.FreezeBuildError, "omit data_digest"):
            freeze_build.assemble_expect(manifests={"code_digest": self.DIGEST})
        complete = {
            "code_digest": "1" * 64,
            "data_digest": "2" * 64,
            "backend_digest": "3" * 64,
            "stationarity_digest": "4" * 64,
            "overlap_pairs_digest": "5" * 64,
        }
        document = freeze_build.assemble_expect(manifests=complete)
        self.assertEqual(document["manifests"], complete)

    def test_benchmark_status_records_a_selected_bridge_as_selected(self) -> None:
        from abacus_core.benchmarks.tuning import FrozenConfig

        configs = {
            ("bridge", 6): FrozenConfig(
                family="bridge", h=6, candidate_id="B1", config_hash=self.DIGEST, pooled_mse=0.1,
            ),
            ("sarima", 6): FrozenConfig(
                family="sarima", h=6, candidate_id="S4", config_hash="b" * 64, pooled_mse=0.2,
            ),
        }
        rows = { (row["benchmark_id"], row["horizon"]): row for row in freeze_build.benchmark_status_from_harness(configs) }
        bridge = rows[("bridge", 6)]
        self.assertEqual(bridge["status"], "selected")
        self.assertEqual(bridge["candidate_id"], "B1")
        self.assertEqual(bridge["results_digest"], self.DIGEST)
        sarima = rows[("sarima", 6)]
        self.assertEqual(sarima["status"], "selected")
        self.assertEqual(sarima["candidate_id"], "S4")
        self.assertEqual(sarima["results_digest"], "b" * 64)
        missing = rows[("xgboost", 1)]
        self.assertEqual(missing["status"], "not_evaluated")

    def test_write_freeze_inputs_cli_writes_the_mase_file(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            out = Path(raw) / "mase.json"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(
                    ["write-freeze-inputs", "--mase-out", str(out), "--mase-digest", self.DIGEST]
                )
            self.assertEqual(code, 0, buffer.getvalue())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["digest"], self.DIGEST)
            self.assertEqual(payload["reference_id"], freeze_build.MASE_REFERENCE_ID)


if __name__ == "__main__":
    unittest.main()
