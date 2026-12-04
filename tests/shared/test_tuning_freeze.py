"""Freeze, policy-guard and OOS-handoff contract tests (Task 6a.1.3).

Every record here is synthetic.  ``synthetic_test_freeze`` builds it from the
real approved registry so the verifier is genuinely exercised, but the record is
permanently ``test_only`` and ``require_frozen`` refuses it.  Nothing in this
file writes a production freeze, fits a model or reads data.
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.tuning import cli, search
from abacus_core.tuning.freeze import (
    APPROVED_LAMBDAS,
    FALLBACK_RULE,
    FREEZE_SCHEMA,
    OOS_ARMS,
    BenchmarkFreeze,
    CellFreeze,
    ExpectedContext,
    FixedPolicy,
    FreezeManifests,
    FreezeRecord,
    FreezeViolation,
    GraphProvenance,
    MaseReference,
    OriginGeometry,
    OriginSet,
    PlanIdentity,
    SelectedConfig,
    SelectionTrace,
    _digest,
    check_freeze,
    decode_candidate_id,
    load_frozen,
    oos_config,
    record_from_document,
    require_frozen,
    require_no_retuning,
    require_test_graph_access,
    synthetic_test_freeze,
    write_freeze,
)
from abacus_core.tuning.protocol import (
    OOS_SEEDS,
    SUPERVISIONS,
    VALIDATION_SEEDS,
    Cell,
    SearchPlan,
    all_cells,
)
from abacus_core.tuning.registry import (
    BASELINE_HEAD_ID,
    BASELINE_NEURAL_ID,
    CPI_ONLY_LOSS_WEIGHT,
    DF_FLOORS,
    FIXED_CONSTANTS,
    FORECAST_ALL_BASE_LOSS_WEIGHT,
    FORECAST_ALL_PROFILES,
    HEAD_PROFILES,
    NEURAL_PROFILES,
    registry_digest,
)
from abacus_core.tuning.selection import Evaluation, select_min_mse

FULL_MASK_ORIGINS_PER_FOLD = 2


def geometry_for(record: FreezeRecord, *, origins_per_fold: int = FULL_MASK_ORIGINS_PER_FOLD) -> dict[str, OriginGeometry]:
    return {
        item.cell.cell_id: OriginGeometry(
            folds=item.folds, origins_per_fold=origins_per_fold
        )
        for item in record.cells
    }


def masks_for(record: FreezeRecord) -> dict[str, str]:
    return {item.cell.cell_id: item.origins.mask_digest for item in record.cells}


def full_context(record: FreezeRecord) -> ExpectedContext:
    """The approved context with every data-dependent input supplied."""
    return ExpectedContext.approved(
        manifests=record.manifests,
        geometry=geometry_for(record),
        masks=masks_for(record),
    )


def cell_of(record: FreezeRecord, cell: Cell) -> CellFreeze:
    return record.cell(cell)


def with_floor(item: CellFreeze, floor: int, *, final_digest: str | None = None) -> CellFreeze:
    """The selected floor and graph provenance, re-published at another approved floor.

    This moves only the configuration and the graph; the winning candidate id
    still names the old floor, so a caller that wants a *consistent* record must
    re-publish the winner too (``with_winner``), because the freeze checks that
    the winner decodes to the selected settings.
    """
    selected = replace(item.selected, df_floor=floor)
    graph = replace(
        item.graph,
        df_floor=floor,
        final_digest=item.graph.final_digest if final_digest is None else final_digest,
    )
    return replace(item, selected=selected, graph=graph)


def replace_cell(record: FreezeRecord, item: CellFreeze) -> FreezeRecord:
    return replace(
        record,
        cells=tuple(item if other.cell == item.cell else other for other in record.cells),
    )


def with_winner(item: CellFreeze, losses: tuple[tuple[str, float], ...]) -> CellFreeze:
    """The same cell freeze with a different evaluated union, and its minimum as winner."""
    evaluations = tuple(Evaluation(candidate_id=name, loss=loss) for name, loss in losses)
    winner = select_min_mse(evaluations)
    return replace(
        item,
        selected_candidate_id=winner,
        candidate_ids=tuple(sorted(name for name, _ in losses)),
        selection=SelectionTrace(evaluations=evaluations, winner=winner),
    )


def forecast_all_cell(record: FreezeRecord) -> Cell:
    return next(item.cell for item in record.cells if item.cell.supervision == "forecast_all")


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="abacus-tuning-freeze-")
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    def path(self, name: str) -> Path:
        return self.directory / name


class FreezeRoundTripTest(TempDirTestCase):
    def test_a_synthetic_freeze_round_trips_through_canonical_json(self) -> None:
        record = synthetic_test_freeze()
        target = self.path("freeze.json")
        digest = write_freeze(record, target)
        self.assertEqual(digest, record.freeze_digest)
        self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")

        loaded = load_frozen(target)
        self.assertEqual(loaded.to_dict(), record.to_dict())
        self.assertEqual(loaded.freeze_digest, record.freeze_digest)
        self.assertEqual(loaded.schema, FREEZE_SCHEMA)
        self.assertTrue(loaded.test_only)

        text = target.read_text(encoding="utf-8")
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(
            json.loads(text),
            json.loads(json.dumps(record.to_dict(), sort_keys=True, allow_nan=False)),
        )

    def test_the_digest_covers_the_canonical_payload_only(self) -> None:
        record = synthetic_test_freeze()
        document = record.to_dict()
        without_digest = {key: value for key, value in document.items() if key != "freeze_digest"}
        self.assertEqual(
            record.freeze_digest,
            __import__("hashlib").sha256(
                json.dumps(
                    without_digest,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        )
        self.assertNotIn(str(self.directory), json.dumps(document))
        self.assertNotIn("timestamp", json.dumps(document).lower())

    def test_writing_over_an_existing_freeze_is_refused(self) -> None:
        target = self.path("freeze.json")
        write_freeze(synthetic_test_freeze(), target)
        with self.assertRaises(FreezeViolation) as caught:
            write_freeze(synthetic_test_freeze(), target)
        self.assertIn("refusing to overwrite", str(caught.exception))

    def test_a_one_byte_tamper_is_detected(self) -> None:
        target = self.path("freeze.json")
        write_freeze(synthetic_test_freeze(), target)
        text = target.read_text(encoding="utf-8")
        digest_start = text.index('"final_digest": "') + len('"final_digest": "')
        tampered = text[:digest_start] + ("0" if text[digest_start] != "0" else "1") + text[digest_start + 1 :]
        self.assertNotEqual(tampered, text)
        target.write_text(tampered, encoding="utf-8", newline="\n")
        with self.assertRaises(FreezeViolation) as caught:
            load_frozen(target)
        self.assertIn("freeze_digest does not match", str(caught.exception))

    def test_a_changed_loss_is_detected_even_though_the_edit_is_one_value(self) -> None:
        target = self.path("freeze.json")
        write_freeze(synthetic_test_freeze(), target)
        text = target.read_text(encoding="utf-8")
        tampered = text.replace('"loss": 0.012345', '"loss": 0.012346', 1)
        self.assertNotEqual(tampered, text)
        target.write_text(tampered, encoding="utf-8", newline="\n")
        with self.assertRaises(FreezeViolation):
            load_frozen(target)

    def test_malformed_json_is_refused(self) -> None:
        target = self.path("freeze.json")
        target.write_text("{", encoding="utf-8")
        with self.assertRaises(FreezeViolation) as caught:
            load_frozen(target)
        self.assertIn("not canonical finite JSON", str(caught.exception))

    def test_a_missing_field_is_refused(self) -> None:
        document = synthetic_test_freeze().to_dict()
        del document["policy"]
        with self.assertRaises(FreezeViolation) as caught:
            record_from_document(json.loads(json.dumps(document)))
        self.assertIn("missing fields", str(caught.exception))

    def test_an_unknown_top_level_field_is_refused(self) -> None:
        document = synthetic_test_freeze().to_dict()
        document["approved_by"] = "nobody"
        with self.assertRaises(FreezeViolation) as caught:
            record_from_document(json.loads(json.dumps(document)))
        self.assertIn("unknown fields", str(caught.exception))
        self.assertIn("approved_by", str(caught.exception))

    def test_an_unknown_nested_field_is_refused(self) -> None:
        for target in ("cells", "policy", "manifests", "plan"):
            document = synthetic_test_freeze().to_dict()
            if target == "cells":
                document["cells"][0]["note"] = "smuggled"
            else:
                document[target]["note"] = "smuggled"
            with self.subTest(target=target):
                with self.assertRaises(FreezeViolation) as caught:
                    record_from_document(json.loads(json.dumps(document)))
                self.assertIn("unknown fields", str(caught.exception))

    def test_a_non_hex_digest_is_refused(self) -> None:
        with self.assertRaises(FreezeViolation):
            FreezeManifests(
                code_digest="NOT-A-DIGEST",
                data_digest="0" * 64,
                backend_digest="1" * 64,
                stationarity_digest="2" * 64,
                overlap_pairs_digest="3" * 64,
            )


class FixedPolicyTest(unittest.TestCase):
    def test_the_policy_is_the_registry_s_28_fixed_controls(self) -> None:
        policy = FixedPolicy.approved()
        self.assertEqual(len(FIXED_CONSTANTS), 28)
        table = {item.name: item.value for item in FIXED_CONSTANTS}
        self.assertEqual(policy.granger_lag_count, table["granger_lag_count"])
        self.assertEqual(policy.fourier_order, table["fourier_order"])
        self.assertEqual(policy.bh_q, table["bh_q"])
        self.assertEqual(policy.fallback_min_observations, table["fallback_min_observations"])
        self.assertEqual(policy.aggregation, "mean")
        self.assertEqual(policy.validation_seeds, VALIDATION_SEEDS)
        self.assertEqual(policy.oos_seeds, OOS_SEEDS)
        self.assertEqual(policy.baseline_head_id, BASELINE_HEAD_ID)
        self.assertEqual(policy.baseline_neural_id, BASELINE_NEURAL_ID)
        self.assertEqual(set(policy.to_dict()), {item.name for item in FIXED_CONSTANTS})

    def test_an_unknown_fixed_control_is_refused_rather_than_ignored(self) -> None:
        extra = FIXED_CONSTANTS + (FIXED_CONSTANTS[0].__class__("new_knob", 1),)
        with self.assertRaises(FreezeViolation) as caught:
            FixedPolicy.from_constants(extra)
        self.assertIn("new_knob", str(caught.exception))
        with self.assertRaises(FreezeViolation):
            FixedPolicy.from_constants(FIXED_CONSTANTS[:-1])

    def test_the_policy_round_trips_through_its_document(self) -> None:
        policy = FixedPolicy.approved()
        self.assertEqual(FixedPolicy.from_dict(policy.to_dict()), policy)


class IndependentVerificationTest(unittest.TestCase):
    def test_the_approved_context_accepts_the_approved_record(self) -> None:
        record = synthetic_test_freeze()
        check = check_freeze(record, ExpectedContext.approved())
        self.assertTrue(check.ok, check.reasons)
        self.assertEqual(check.unverified, ("manifests", "geometry", "masks"))
        self.assertFalse(check.authorises_real_execution)

    def test_a_fully_supplied_context_verifies_every_expectation(self) -> None:
        record = synthetic_test_freeze()
        check = check_freeze(record, full_context(record))
        self.assertTrue(check.ok, check.reasons)
        self.assertEqual(check.unverified, ())
        # Still false, because the artefact itself is test-only.
        self.assertFalse(check.authorises_real_execution)

    def test_a_rehashed_wrong_policy_is_rejected_against_the_external_expectation(self) -> None:
        record = synthetic_test_freeze()
        for field, wrong in (
            ("fourier_order", 3),
            ("granger_lag_count", 12),
            ("bh_q", 0.1),
            ("fallback_min_observations", 20),
            ("aggregation", "median"),
            ("primary_reference_long_horizon", "ols_f"),
        ):
            tampered = replace(record, policy=replace(record.policy, **{field: wrong}))
            # The record is self-consistent: its own hash was recomputed.
            self.assertNotEqual(tampered.freeze_digest, record.freeze_digest)
            with self.subTest(field=field):
                check = check_freeze(tampered, ExpectedContext.approved())
                self.assertFalse(check.ok)
                self.assertTrue(
                    any(field in reason for reason in check.reasons), check.reasons
                )
                with self.assertRaises(FreezeViolation) as caught:
                    require_frozen(tampered, full_context(tampered))
                self.assertIn(field, str(caught.exception))

    def test_a_rehashed_wrong_registry_digest_is_rejected(self) -> None:
        record = replace(synthetic_test_freeze(), registry_digest="a" * 64)
        check = check_freeze(record, ExpectedContext.approved())
        self.assertFalse(check.ok)
        self.assertIn("registry digest", " ".join(check.reasons))

    def test_a_rehashed_wrong_plan_digest_is_rejected(self) -> None:
        record = replace(synthetic_test_freeze(), plan=PlanIdentity(name="baseline", digest="b" * 64))
        check = check_freeze(record, ExpectedContext.approved())
        self.assertFalse(check.ok)
        self.assertIn("plan digest", " ".join(check.reasons))

    def test_a_rehashed_wrong_manifest_is_rejected_when_the_context_supplies_them(self) -> None:
        record = synthetic_test_freeze()
        approved = full_context(record)
        for field in (
            "code_digest",
            "data_digest",
            "backend_digest",
            "stationarity_digest",
            "overlap_pairs_digest",
        ):
            tampered = replace(record, manifests=replace(record.manifests, **{field: "c" * 64}))
            with self.subTest(field=field):
                check = check_freeze(tampered, approved)
                self.assertFalse(check.ok)
                self.assertIn(field, " ".join(check.reasons))

    def test_a_rehashed_wrong_mask_is_rejected_when_the_context_supplies_it(self) -> None:
        record = synthetic_test_freeze()
        approved = full_context(record)
        cell = all_cells()[0]
        item = cell_of(record, cell)
        partial = replace(item, origins=OriginSet(
            expected=item.origins.expected,
            evaluated=item.origins.evaluated,
            scored=(0, 2),
        ))
        tampered = replace_cell(record, partial)
        self.assertNotEqual(partial.origins.mask_digest, item.origins.mask_digest)
        check = check_freeze(tampered, approved)
        self.assertFalse(check.ok)
        self.assertIn("scoring mask digest", " ".join(check.reasons))

    def test_a_wrong_mask_digest_on_disk_is_refused_by_the_loader(self) -> None:
        document = synthetic_test_freeze().to_dict()
        document["cells"][0]["origins"]["mask_digest"] = "d" * 64
        document["freeze_digest"] = "0" * 64
        with self.assertRaises(FreezeViolation) as caught:
            record_from_document(json.loads(json.dumps(document)))
        self.assertIn("mask_digest", str(caught.exception))

    def test_wrong_seed_roles_are_rejected(self) -> None:
        record = synthetic_test_freeze()
        cell = all_cells()[0]
        item = cell_of(record, cell)
        tampered = replace_cell(record, replace(item, seeds=OOS_SEEDS))
        check = check_freeze(tampered, ExpectedContext.approved())
        self.assertFalse(check.ok)
        self.assertIn("not the approved validation seeds", " ".join(check.reasons))

    def test_missing_origins_are_rejected_by_the_expected_geometry(self) -> None:
        record = synthetic_test_freeze(origins_per_fold=1)
        approved = ExpectedContext.approved(
            geometry=geometry_for(synthetic_test_freeze(), origins_per_fold=2)
        )
        check = check_freeze(record, approved)
        self.assertFalse(check.ok)
        self.assertIn("evaluated origins", " ".join(check.reasons))

    def test_a_record_that_omits_a_cell_is_rejected(self) -> None:
        record = synthetic_test_freeze(cells=(Cell(horizon=1, supervision="cpi_only"),))
        check = check_freeze(record, ExpectedContext.approved())
        self.assertFalse(check.ok)
        self.assertIn("omits approved cells", " ".join(check.reasons))

    def test_a_record_with_a_cell_the_plan_does_not_tune_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        narrowed = replace(
            ExpectedContext.approved(), cells=(Cell(horizon=1, supervision="cpi_only"),)
        )
        check = check_freeze(record, narrowed)
        self.assertFalse(check.ok)
        self.assertIn("does not tune", " ".join(check.reasons))

    def test_a_floor_outside_the_expected_set_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        cell = Cell(horizon=1, supervision="cpi_only")
        tampered = replace_cell(record, with_floor(cell_of(record, cell), 20))
        narrowed = replace(ExpectedContext.approved(), df_floors=(15, 30))
        check = check_freeze(tampered, narrowed)
        self.assertFalse(check.ok)
        self.assertIn("df floor 20 is not in the approved floors", " ".join(check.reasons))

    def test_the_same_final_graph_at_two_floors_is_accepted(self) -> None:
        # Spec A.3.3 fixes the final-graph digest to the graph, not the floor, so
        # two floors that both fall back (or whose extra admitted pairs do not
        # survive BH) publish the same graph.  The two supervision arms of one
        # horizon share one graph and are tuned independently, so they can reach
        # different floors with identical final digests in a correct freeze.
        record = synthetic_test_freeze()
        first, second = all_cells()[0], all_cells()[1]
        self.assertEqual(first.horizon, second.horizon)
        self.assertNotEqual(first.supervision, second.supervision)
        source = cell_of(record, first)
        moved = with_floor(cell_of(record, second), 20, final_digest=source.graph.final_digest)
        # The winning id has to follow the floor: the freeze now requires it to
        # decode to the selected configuration, which is at floor 20 here.
        shared = with_winner(moved, (("C-A4-N9-G20", 0.001), ("C-A4-N3-G15", 0.9)))
        legitimate = replace_cell(record, shared)

        check = check_freeze(legitimate, full_context(legitimate))
        self.assertTrue(check.ok, check.reasons)
        self.assertEqual(check.reasons, ())

    def test_a_head_row_whose_values_do_not_match_its_id_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        cell = all_cells()[0]
        item = cell_of(record, cell)
        baseline = item.selected.head
        impostor = next(
            row
            for row in HEAD_PROFILES
            if (row.short_lag_count, row.volatility_window)
            != (baseline.short_lag_count, baseline.volatility_window)
        )
        # The id is the approved one but the values are another row's.
        mismatched = type(baseline)(
            candidate_id=baseline.candidate_id,
            short_lag_count=impostor.short_lag_count,
            volatility_window=impostor.volatility_window,
        )
        swapped = replace(item, selected=replace(item.selected, head=mismatched))
        check = check_freeze(replace_cell(record, swapped), ExpectedContext.approved())
        self.assertFalse(check.ok)
        self.assertIn("approved row is", " ".join(check.reasons))

    def test_a_neural_row_whose_values_do_not_match_its_id_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        cell = all_cells()[0]
        item = cell_of(record, cell)
        baseline = item.selected.neural
        impostor = next(
            row
            for row in NEURAL_PROFILES
            if row.learning_rate != baseline.learning_rate or row.width != baseline.width
        )
        mismatched = type(baseline)(
            candidate_id=baseline.candidate_id,
            learning_rate=impostor.learning_rate,
            width=impostor.width,
            shared_dropout=impostor.shared_dropout,
            epochs=impostor.epochs,
        )
        swapped = replace(item, selected=replace(item.selected, neural=mismatched))
        check = check_freeze(replace_cell(record, swapped), ExpectedContext.approved())
        self.assertFalse(check.ok)
        self.assertIn("approved row is", " ".join(check.reasons))

    def test_a_wrong_lambda_for_the_supervision_arm_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        cell = Cell(horizon=1, supervision="cpi_only")
        item = cell_of(record, cell)
        with self.assertRaises(FreezeViolation):
            replace(item, selected=replace(item.selected, lambda_weight=0.2))
        self.assertIn(0.2, APPROVED_LAMBDAS)

    def test_an_incomplete_result_set_is_rejected(self) -> None:
        record = replace(synthetic_test_freeze(), complete=False)
        check = check_freeze(record, full_context(record))
        self.assertFalse(check.ok)
        self.assertIn("incomplete result set", " ".join(check.reasons))

    def test_the_check_does_not_trust_the_records_own_copies(self) -> None:
        """A record that agrees with itself but not with the context must fail."""
        record = synthetic_test_freeze()
        wrong = replace(record, policy=replace(record.policy, bh_q=0.2))
        self.assertTrue(check_freeze(wrong, replace(ExpectedContext.approved(), policy=wrong.policy)).ok)
        self.assertFalse(check_freeze(wrong, ExpectedContext.approved()).ok)


class SelectionReproductionTest(unittest.TestCase):
    def test_the_recorded_winner_is_the_minimum_eligible_pooled_mse(self) -> None:
        record = synthetic_test_freeze()
        for item in record.cells:
            with self.subTest(cell=item.cell.cell_id):
                self.assertEqual(
                    select_min_mse(item.selection.evaluations), item.selected_candidate_id
                )
                self.assertEqual(item.selection.winner, item.selected_candidate_id)

    def test_a_trace_whose_winner_is_not_the_minimum_cannot_be_built(self) -> None:
        evaluations = (
            Evaluation("C-A4-N9-G30", 0.01),
            Evaluation("C-A4-N3-G20", 0.02),
        )
        with self.assertRaises(FreezeViolation) as caught:
            SelectionTrace(evaluations=evaluations, winner="C-A4-N3-G20")
        self.assertIn("minimum eligible", str(caught.exception))

    def test_an_incomplete_candidate_cannot_be_the_recorded_winner(self) -> None:
        evaluations = (
            Evaluation("I-broken", 0.001, complete=False),
            Evaluation("C-A4-N9-G30", 0.5),
        )
        with self.assertRaises(FreezeViolation):
            SelectionTrace(evaluations=evaluations, winner="I-broken")
        self.assertEqual(
            SelectionTrace(evaluations=evaluations, winner="C-A4-N9-G30").winner,
            "C-A4-N9-G30",
        )

    def test_a_retuned_candidate_cannot_be_added_under_the_old_winner(self) -> None:
        record = synthetic_test_freeze()
        cell = all_cells()[0]
        item = cell_of(record, cell)
        retuned = item.selection.evaluations + (Evaluation("C-A1-N1-G15", 0.000001),)
        with self.assertRaises(FreezeViolation):
            SelectionTrace(evaluations=retuned, winner=item.selected_candidate_id)

    def test_the_selected_configuration_matches_the_winning_composite_id(self) -> None:
        record = synthetic_test_freeze()
        for item in record.cells:
            self.assertEqual(item.selected.composite_id, item.selected_candidate_id)

    def test_a_graph_floor_that_differs_from_the_selected_floor_is_refused(self) -> None:
        record = synthetic_test_freeze()
        cell = all_cells()[0]
        item = cell_of(record, cell)
        with self.assertRaises(FreezeViolation) as caught:
            replace(item, graph=replace(item.graph, df_floor=20))
        self.assertIn("graph provenance floor", str(caught.exception))


class CandidateIdDecodingTest(unittest.TestCase):
    """The two legal id forms must decode to the settings they name."""

    def test_an_initial_profile_and_its_composite_decode_to_the_same_settings(self) -> None:
        initial = decode_candidate_id("I-N9", supervision="cpi_only")
        composite = decode_candidate_id("C-A4-N9-G30", supervision="cpi_only")
        self.assertEqual(initial.settings(), composite.settings())
        self.assertEqual(initial.head.candidate_id, BASELINE_HEAD_ID)
        self.assertEqual(initial.neural.candidate_id, BASELINE_NEURAL_ID)
        self.assertEqual(initial.df_floor, 30)
        self.assertEqual(initial.lambda_weight, CPI_ONLY_LOSS_WEIGHT)
        self.assertEqual(composite.to_dict(), initial.to_dict())

    def test_the_supervision_supplies_the_lambda_the_id_does_not_name(self) -> None:
        cpi_only = decode_candidate_id("C-A4-N9-G30", supervision="cpi_only")
        forecast_all = decode_candidate_id("C-A4-N9-G30", supervision="forecast_all")
        self.assertEqual(cpi_only.lambda_weight, CPI_ONLY_LOSS_WEIGHT)
        self.assertEqual(forecast_all.lambda_weight, FORECAST_ALL_BASE_LOSS_WEIGHT)
        self.assertNotEqual(cpi_only.settings(), forecast_all.settings())

    def test_a_forecast_all_addition_names_its_own_lambda_and_base_row(self) -> None:
        addition = decode_candidate_id("C-A4-F15-G30", supervision="forecast_all")
        self.assertEqual(addition.neural.candidate_id, BASELINE_NEURAL_ID)
        self.assertEqual(addition.lambda_weight, 0.1)
        self.assertNotEqual(
            addition.settings(),
            decode_candidate_id("C-A4-N9-G30", supervision="forecast_all").settings(),
        )

    def test_a_malformed_or_unapproved_id_is_refused(self) -> None:
        for candidate_id in (
            "",
            "C-A4-N9",
            "A4-N9-G30",
            "C-A9-N9-G30",
            "C-A4-N99-G30",
            "C-A4-N9-G25",
            "I-broken",
            "I-A4-N9",
            "I-N9-G30",
        ):
            with self.subTest(candidate_id=candidate_id), self.assertRaises(FreezeViolation):
                decode_candidate_id(candidate_id, supervision="cpi_only")

    def test_an_initial_profile_id_names_no_head_and_no_floor(self) -> None:
        # The staged search emits I-<profile>; I-<head>-<profile> was never a
        # candidate id, and the refusal has to say which form is accepted.
        with self.assertRaises(FreezeViolation) as caught:
            decode_candidate_id("I-A4-N9", supervision="cpi_only")
        self.assertIn("I-<profile>", str(caught.exception))
        self.assertIn("I-N9", str(caught.exception))


class CandidateIdAgreementTest(unittest.TestCase):
    """The search generates the ids the freeze must accept: one grammar, one decode."""

    def _registered_ids(self) -> list[tuple[str, str]]:
        cases: list[tuple[str, str]] = []
        for supervision in SUPERVISIONS:
            profiles = list(NEURAL_PROFILES)
            if supervision == "forecast_all":
                profiles.extend(FORECAST_ALL_PROFILES)
            for row in profiles:
                cases.append((f"I-{row.candidate_id}", supervision))
                for head in HEAD_PROFILES:
                    for floor in DF_FLOORS:
                        cases.append(
                            (
                                f"C-{head.candidate_id}-{row.candidate_id}-G{floor:02d}",
                                supervision,
                            )
                        )
        return cases

    def test_the_search_and_the_freeze_decode_every_registered_id_identically(self) -> None:
        cases = self._registered_ids()
        # 2 arms x 12 N rows x (1 initial + 6 heads x 3 floors) = 456, plus
        # forecast-all's 6 F rows x 19 = 114.
        self.assertEqual(len(cases), 570)
        for candidate_id, supervision in cases:
            with self.subTest(candidate_id=candidate_id, supervision=supervision):
                staged = search.decode_candidate_id(candidate_id, supervision)
                frozen = decode_candidate_id(candidate_id, supervision=supervision)
                self.assertEqual(staged.head_id, frozen.head.candidate_id)
                self.assertEqual(staged.base_neural_id, frozen.neural.candidate_id)
                self.assertEqual(staged.lambda_weight, frozen.lambda_weight)
                self.assertEqual(staged.df_floor, frozen.df_floor)
                self.assertEqual(
                    staged.stage,
                    "initial_profiles" if candidate_id.startswith("I-") else "cross_block",
                )

    def test_the_search_and_the_freeze_refuse_the_same_spellings(self) -> None:
        for candidate_id in ("I-A4-N9", "I-N9-G30", "C-A4-N9", "I-N99", "C-A9-N9-G30"):
            with self.subTest(candidate_id=candidate_id):
                with self.assertRaises(FreezeViolation):
                    decode_candidate_id(candidate_id, supervision="cpi_only")
                with self.assertRaises(ContractViolation):
                    search.decode_candidate_id(candidate_id, "cpi_only")


class DecodedWinnerTest(unittest.TestCase):
    """The freeze must lock the winning configuration, compared by decoded settings."""

    def test_the_reviewer_reproduction_is_rejected(self) -> None:
        # Selected A4/N9/floor 30; the trace's minimum is A4/N3/floor 20.
        record = synthetic_test_freeze()
        item = cell_of(record, all_cells()[0])
        self.assertEqual(item.selected.composite_id, "C-A4-N9-G30")
        challenged = with_winner(
            item, (("C-A4-N3-G20", 0.001), ("C-A4-N9-G30", 0.9))
        )
        self.assertEqual(challenged.selected_candidate_id, "C-A4-N3-G20")
        tampered = replace_cell(record, challenged)
        check = check_freeze(tampered, full_context(tampered))
        self.assertFalse(check.ok)
        # The winner/selected disagreement is the only contradiction in the record.
        self.assertEqual(len(check.reasons), 1, check.reasons)
        self.assertIn("C-A4-N3-G20", check.reasons[0])
        self.assertIn("decodes to", check.reasons[0])
        self.assertIn("selected configuration", check.reasons[0])

    def test_an_initial_profile_winner_naming_the_same_settings_passes(self) -> None:
        # No id-string comparison: I-N9 and C-A4-N9-G30 are one configuration.
        record = synthetic_test_freeze()
        challenged = replace(
            record,
            cells=tuple(
                with_winner(item, (("I-N9", 0.001), ("C-A4-N9-G30", 0.9)))
                for item in record.cells
            ),
        )
        for item in challenged.cells:
            self.assertEqual(item.selected_candidate_id, "I-N9")
            self.assertNotEqual(
                item.selected_candidate_id, item.selected.composite_id
            )
        check = check_freeze(challenged, full_context(challenged))
        self.assertTrue(check.ok, check.reasons)

    def test_a_real_staged_search_winner_freezes(self) -> None:
        """The ids ``run_staged_search`` returns are the ids the freeze must accept.

        ``test_tuning_staged.UnionSelectionTest`` pins that an initial profile can
        be the union's minimum and that the winner keeps its ``I-`` id, so a
        freeze that only understood ``I-<head>-<profile>`` refused the search's
        own winner.
        """
        record = synthetic_test_freeze()
        cpi_cell = next(
            item.cell for item in record.cells if item.cell.supervision == "cpi_only"
        )
        cpi_winner = with_winner(
            cell_of(record, cpi_cell), (("I-N9", 0.001), ("C-A4-N9-G30", 0.9))
        )
        self.assertEqual(cpi_winner.selected_candidate_id, "I-N9")
        self.assertEqual(
            decode_candidate_id("I-N9", supervision="cpi_only").settings(),
            cpi_winner.selected.settings(),
        )
        cpi_record = replace_cell(record, cpi_winner)
        cpi_check = check_freeze(cpi_record, full_context(cpi_record))
        self.assertTrue(cpi_check.ok, cpi_check.reasons)

        forecast_cell = forecast_all_cell(record)
        forecast_winner = with_winner(
            cell_of(record, forecast_cell), (("I-F15", 0.001), ("C-A4-N9-G30", 0.9))
        )
        forecast_winner = replace(
            forecast_winner,
            selected=replace(forecast_winner.selected, lambda_weight=0.1),
        )
        self.assertEqual(forecast_winner.selected_candidate_id, "I-F15")
        self.assertEqual(
            decode_candidate_id("I-F15", supervision="forecast_all").settings(),
            forecast_winner.selected.settings(),
        )
        forecast_record = replace_cell(record, forecast_winner)
        forecast_check = check_freeze(forecast_record, full_context(forecast_record))
        self.assertTrue(forecast_check.ok, forecast_check.reasons)

    def test_the_old_i_head_profile_spelling_cannot_be_frozen(self) -> None:
        record = synthetic_test_freeze()
        item = cell_of(record, all_cells()[0])
        challenged = with_winner(item, (("I-A4-N9", 0.001), ("C-A4-N9-G30", 0.9)))
        tampered = replace_cell(record, challenged)
        check = check_freeze(tampered, full_context(tampered))
        self.assertFalse(check.ok)
        self.assertTrue(
            any("I-<profile>" in reason for reason in check.reasons), check.reasons
        )

    def test_a_winner_at_another_df_floor_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        item = cell_of(record, all_cells()[0])
        challenged = with_winner(
            item, (("C-A4-N9-G15", 0.001), ("C-A4-N9-G30", 0.9))
        )
        tampered = replace_cell(record, challenged)
        check = check_freeze(tampered, full_context(tampered))
        self.assertFalse(check.ok)
        self.assertEqual(len(check.reasons), 1, check.reasons)
        self.assertIn("decodes to", check.reasons[0])
        self.assertIn("'df_floor': 15", check.reasons[0])

    def test_a_winner_at_another_lambda_is_rejected(self) -> None:
        record = synthetic_test_freeze()
        cell = forecast_all_cell(record)
        item = cell_of(record, cell)
        self.assertEqual(item.selected.lambda_weight, FORECAST_ALL_BASE_LOSS_WEIGHT)
        # F15 is N9 at lambda 0.1, not the selected forecast-all base weight.
        challenged = with_winner(
            item, (("C-A4-F15-G30", 0.001), ("C-A4-N9-G30", 0.9))
        )
        tampered = replace_cell(record, challenged)
        check = check_freeze(tampered, full_context(tampered))
        self.assertFalse(check.ok)
        self.assertEqual(len(check.reasons), 1, check.reasons)
        self.assertIn("decodes to", check.reasons[0])
        self.assertIn("'lambda': 0.1", check.reasons[0])

    def test_the_gate_refuses_the_same_disagreement(self) -> None:
        record = synthetic_test_freeze()
        challenged = with_winner(
            cell_of(record, all_cells()[0]),
            (("C-A4-N3-G20", 0.001), ("C-A4-N9-G30", 0.9)),
        )
        tampered = replace(replace_cell(record, challenged), test_only=False)
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(tampered, full_context(tampered))
        self.assertIn("C-A4-N3-G20", str(caught.exception))


class GuardTest(unittest.TestCase):
    def test_a_test_only_freeze_is_rejected_by_the_real_gate(self) -> None:
        record = synthetic_test_freeze()
        self.assertTrue(record.test_only)
        check = check_freeze(record, full_context(record))
        self.assertTrue(check.ok, check.reasons)
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(record, full_context(record))
        self.assertIn("test-only", str(caught.exception))

    def test_the_gate_refuses_an_expectation_the_caller_did_not_supply(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False)
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(record, ExpectedContext.approved())
        self.assertIn("unverified", str(caught.exception))
        self.assertIn("manifests", str(caught.exception))

    def test_a_verified_complete_real_record_passes_the_gate(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False)
        self.assertIs(require_frozen(record, full_context(record)), record)

    def test_an_incomplete_record_is_refused_by_the_gate(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False, complete=False)
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(record, full_context(record))
        self.assertIn("incomplete result set", str(caught.exception))

    def test_test_graph_access_needs_a_verified_real_freeze(self) -> None:
        record = synthetic_test_freeze()
        with self.assertRaises(FreezeViolation) as caught:
            require_test_graph_access(record, full_context(record))
        self.assertIn("test-only", str(caught.exception))
        real = replace(record, test_only=False)
        self.assertIs(require_test_graph_access(real, full_context(real)), real)
        object.__setattr__(real.cells[0].graph, "final_digest", "")
        object.__setattr__(real, "freeze_digest", _digest(real._payload()))
        with self.assertRaises(FreezeViolation) as missing:
            require_test_graph_access(real, full_context(real))
        self.assertIn("final graph", str(missing.exception))

    def test_post_freeze_retuning_is_refused(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False)
        context = full_context(record)
        for cell in all_cells():
            with self.subTest(cell=cell.cell_id):
                with self.assertRaises(FreezeViolation) as caught:
                    require_no_retuning(record, context, [cell])
                self.assertIn("locked by freeze", str(caught.exception))
        require_no_retuning(record, context, [])

    def test_retuning_is_refused_even_when_every_cell_is_requested_together(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False)
        with self.assertRaises(FreezeViolation) as caught:
            require_no_retuning(record, full_context(record), all_cells())
        self.assertIn("h1-cpi_only", str(caught.exception))

    def test_the_gate_refuses_a_record_that_contradicts_the_context(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False)
        wrong = replace(record, policy=replace(record.policy, fourier_order=4))
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(wrong, full_context(wrong))
        self.assertIn("fourier_order", str(caught.exception))

    def test_the_gate_refuses_a_missing_freeze(self) -> None:
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(None, ExpectedContext.approved())  # type: ignore[arg-type]
        self.assertIn("needs a FreezeRecord", str(caught.exception))
        with self.assertRaises(FreezeViolation):
            require_frozen(synthetic_test_freeze(), None)  # type: ignore[arg-type]

    def test_wrong_oos_seeds_are_rejected_by_the_gate(self) -> None:
        record = replace(synthetic_test_freeze(), test_only=False)
        wrong = replace(record, policy=replace(record.policy, oos_seeds=(0, 1, 2, 3)))
        with self.assertRaises(FreezeViolation) as caught:
            require_frozen(wrong, full_context(wrong))
        self.assertIn("oos_seeds", str(caught.exception))

    def test_a_wrong_cell_is_refused_when_the_record_is_asked_for_it(self) -> None:
        record = synthetic_test_freeze()
        absent = Cell(horizon=3, supervision="forecast_all")
        other = synthetic_test_freeze(cells=(Cell(horizon=1, supervision="cpi_only"),))
        with self.assertRaises(FreezeViolation) as caught:
            other.cell(absent)
        self.assertIn("is not in freeze", str(caught.exception))
        self.assertEqual(record.cell(absent).cell.cell_id, "h3-forecast_all")

    def test_a_bridge_benchmark_can_be_recorded_as_selected(self) -> None:
        selected = BenchmarkFreeze(
            benchmark_id="bridge",
            horizon=1,
            status="selected",
            candidate_id="B1",
            detail="B1",
            results_digest="e" * 64,
        )
        record = replace(synthetic_test_freeze(), benchmarks=(selected,))
        self.assertTrue(check_freeze(record, ExpectedContext.approved()).ok)
        self.assertEqual(record.benchmarks[0].status, "selected")
        self.assertEqual(record.benchmarks[0].candidate_id, "B1")

    def test_a_blocked_benchmark_row_carries_no_result(self) -> None:
        blocked = BenchmarkFreeze(
            benchmark_id="bridge",
            horizon=1,
            status="not_evaluated",
            candidate_id=None,
            detail="blocked on PR #193",
            results_digest=None,
        )
        record = replace(synthetic_test_freeze(), benchmarks=(blocked,))
        self.assertTrue(check_freeze(record, ExpectedContext.approved()).ok)
        with self.assertRaises(FreezeViolation):
            BenchmarkFreeze(
                benchmark_id="bridge",
                horizon=1,
                status="not_evaluated",
                candidate_id="B1",
                detail="blocked on PR #193",
                results_digest=None,
            )


class OosHandoffTest(unittest.TestCase):
    def test_the_handoff_inherits_every_cell_with_the_five_oos_seeds(self) -> None:
        record = synthetic_test_freeze()
        config = oos_config(record, allow_test_only=True)
        self.assertEqual(config.seeds, (0, 1, 2, 3, 4))
        self.assertEqual(len(config.seeds), 5)
        self.assertEqual(config.seeds, record.policy.oos_seeds)
        self.assertEqual(config.freeze_digest, record.freeze_digest)
        self.assertEqual([arm.arm_id for arm in config.arms], [arm for arm, _ in OOS_ARMS])
        for arm in config.arms:
            self.assertEqual(len(arm.inherited), len(record.cells))
            for inherited in arm.inherited:
                self.assertEqual(inherited.config, record.cell(inherited.cell).selected)

    def test_the_n_sensitivity_is_h6_only(self) -> None:
        record = synthetic_test_freeze()
        config = oos_config(record, allow_test_only=True)
        self.assertEqual([item.panel_nodes for item in config.sensitivities], [20, 40])
        for sensitivity in config.sensitivities:
            self.assertEqual({item.cell.horizon for item in sensitivity.inherited}, {6})
            self.assertEqual(len(sensitivity.inherited), 2)
            for inherited in sensitivity.inherited:
                self.assertEqual(inherited.config, record.cell(inherited.cell).selected)

    def test_the_handoff_does_not_invent_a_test_fold_set(self) -> None:
        config = oos_config(synthetic_test_freeze(), allow_test_only=True)
        self.assertEqual(config.first_test_fold, 40)
        self.assertNotIn("folds", config.to_dict())

    def test_a_test_only_freeze_is_refused_by_the_handoff(self) -> None:
        with self.assertRaises(FreezeViolation) as caught:
            oos_config(synthetic_test_freeze())
        self.assertIn("test-only", str(caught.exception))

    def test_the_handoff_verifies_the_freeze_against_the_context(self) -> None:
        record = synthetic_test_freeze()
        wrong = replace(record, policy=replace(record.policy, oos_seeds=(0, 1, 2)))
        with self.assertRaises(FreezeViolation) as caught:
            oos_config(wrong, ExpectedContext.approved(), allow_test_only=True)
        self.assertIn("oos_seeds", str(caught.exception))
        good = oos_config(record, ExpectedContext.approved(), allow_test_only=True)
        self.assertEqual(good.seeds, OOS_SEEDS)

    def test_an_incomplete_freeze_is_refused_by_the_handoff(self) -> None:
        record = replace(synthetic_test_freeze(), complete=False)
        with self.assertRaises(FreezeViolation):
            oos_config(record, allow_test_only=True)


class CliTest(TempDirTestCase):
    def run_cli(self, *arguments: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            status = cli.main(["check-freeze", *arguments])
        return status, buffer.getvalue()

    def write(self, name: str, record: FreezeRecord) -> Path:
        target = self.path(name)
        write_freeze(record, target)
        return target

    def test_check_freeze_passes_on_a_valid_synthetic_artifact(self) -> None:
        target = self.write("freeze.json", synthetic_test_freeze())
        status, output = self.run_cli(str(target))
        self.assertEqual(status, 0, output)
        self.assertIn("PASS", output)
        self.assertIn("test-only: yes", output)
        self.assertIn("unverified expectations: manifests, geometry, masks", output)
        self.assertIn("authorises real execution: no", output)

    def test_check_freeze_fails_with_a_reason_on_a_tampered_artifact(self) -> None:
        target = self.write("freeze.json", synthetic_test_freeze())
        text = target.read_text(encoding="utf-8")
        marker = '"raw_digest": "'
        start = text.index(marker) + len(marker)
        tampered = text[:start] + ("f" if text[start] != "f" else "e") + text[start + 1 :]
        target.write_text(tampered, encoding="utf-8", newline="\n")
        status, output = self.run_cli(str(target))
        self.assertEqual(status, 1, output)
        self.assertIn("FAIL", output)
        self.assertIn("freeze_digest does not match", output)

    def test_check_freeze_fails_on_a_rehashed_wrong_policy(self) -> None:
        record = synthetic_test_freeze()
        wrong = replace(record, policy=replace(record.policy, bh_q=0.5))
        target = self.write("freeze.json", wrong)
        status, output = self.run_cli(str(target))
        self.assertEqual(status, 1, output)
        self.assertIn("FAIL", output)
        self.assertIn("bh_q", output)

    def test_check_freeze_require_real_refuses_a_test_only_artifact(self) -> None:
        target = self.write("freeze.json", synthetic_test_freeze())
        status, output = self.run_cli(str(target), "--require-real")
        self.assertEqual(status, 1, output)
        self.assertIn("real gate: FAIL", output)
        self.assertIn("test-only", output)

    def test_check_freeze_accepts_an_expectation_file(self) -> None:
        record = synthetic_test_freeze()
        target = self.write("freeze.json", record)
        expectation = self.path("expect.json")
        expectation.write_text(
            json.dumps(
                {
                    "manifests": record.manifests.to_dict(),
                    "geometry": {
                        cell_id: item.to_dict()
                        for cell_id, item in geometry_for(record).items()
                    },
                    "masks": masks_for(record),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        status, output = self.run_cli(str(target), "--expect", str(expectation))
        self.assertEqual(status, 0, output)
        self.assertNotIn("unverified expectations", output)
        # Every expectation is verified, and the artefact still authorises nothing.
        self.assertIn("authorises real execution: no", output)
        status, output = self.run_cli(
            str(target), "--expect", str(expectation), "--require-real"
        )
        self.assertEqual(status, 1, output)
        self.assertIn("real gate: FAIL", output)
        self.assertIn("test-only", output)

    def test_check_freeze_refuses_an_expectation_file_with_unknown_fields(self) -> None:
        target = self.write("freeze.json", synthetic_test_freeze())
        expectation = self.path("expect.json")
        expectation.write_text(json.dumps({"policy": {}}), encoding="utf-8")
        status, output = self.run_cli(str(target), "--expect", str(expectation))
        self.assertEqual(status, 1, output)
        self.assertIn("unknown fields", output)


class SyntheticArtefactTest(unittest.TestCase):
    def test_a_synthetic_freeze_is_always_marked_test_only(self) -> None:
        record = synthetic_test_freeze()
        self.assertTrue(record.test_only)
        self.assertTrue(record.complete)
        self.assertEqual(record.schema, FREEZE_SCHEMA)
        self.assertEqual(record.registry_digest, registry_digest())
        self.assertEqual(record.plan.digest, SearchPlan.baseline().digest)
        self.assertEqual(record.policy, FixedPolicy.approved())

    def test_a_synthetic_freeze_records_only_approved_candidate_rows(self) -> None:
        record = synthetic_test_freeze()
        heads = {row.candidate_id: row for row in HEAD_PROFILES}
        neural = {row.candidate_id: row for row in NEURAL_PROFILES}
        for item in record.cells:
            self.assertEqual(heads[item.selected.head.candidate_id], item.selected.head)
            self.assertEqual(neural[item.selected.neural.candidate_id], item.selected.neural)

    def test_a_synthetic_freeze_carries_its_own_synthetic_manifests(self) -> None:
        record = synthetic_test_freeze()
        self.assertNotEqual(record.manifests.code_digest, record.manifests.data_digest)
        self.assertNotEqual(record.manifests.stationarity_digest, record.manifests.overlap_pairs_digest)

    def test_a_mase_reference_and_graph_publication_are_always_recorded(self) -> None:
        record = synthetic_test_freeze()
        for item in record.cells:
            self.assertIsInstance(item.mase_reference, MaseReference)
            self.assertEqual(item.graph.fallback_rule, FALLBACK_RULE)
            self.assertNotEqual(item.graph.candidate_digest, item.graph.final_digest)
            self.assertEqual(
                item.graph.fallback_min_observations,
                record.policy.fallback_min_observations,
            )


if __name__ == "__main__":
    unittest.main()
