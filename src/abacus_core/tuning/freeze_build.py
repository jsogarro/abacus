"""Build a freeze record from a verified bundle and a recorded selection (D-P2.1).

Task 6a.EXE-PREGATE2.  The selection is produced by ``run-validation``; this module
turns it into the ``FreezeRecord`` that PR-3.12's out-of-sample run needs, and
refuses to write one it cannot stand behind.

WHAT IS VERIFIED AND WHAT IS ONLY RECORDED
    ``freeze.check_freeze`` is the gate: it re-derives the winner from the recorded
    evaluations, decodes the winner's id back into settings and compares them with
    the record, and checks the folds, seeds, df floor, lambda and fallback rule
    against the approved context.  So the substantive claims are checked by someone
    else's code, not by this module's own assertions.

    Three digests in ``CellFreeze`` are *not* checked by ``check_freeze`` --
    ``results_digest``, ``evidence_digest`` and ``MaseReference.digest`` -- because
    nothing else in the repository can recompute them: the staged search keeps no
    fit artefacts and the MASE denominators live in the notebook.  They are defined
    here as digests of the record's own content, and the docstring of each says
    exactly what it covers.  They are a content seal, not an independent
    attestation, and the freeze says so rather than implying more:

    * ``evidence_digest`` -- the cell's ``SelectionTrace``: every eligible
      candidate's loss and completeness, which is the evidence the winner was
      chosen from. An ineligible row stays in the selection document's trace
      and is left out of this digest. Search marks every head-screen row
      ineligible, and every incomplete pipeline row too (``eligible`` is
      ``complete``). Neither can change the winner, the candidate ids, or
      either digest.
    * ``results_digest`` -- the bundle's ``content_digest`` plus the cell's
      ``(candidate_id, loss, complete)`` rows: the results, tied to the exact
      inputs they were produced on.
    * ``MaseReference.digest`` -- the reference definition applied to the cell's
      fold set.

WHAT IT REFUSES
    A selection with no cells, a selection whose device is unrecorded (the artefact
    must state what produced it), a selection whose bundle digest disagrees with
    the bundle named on the command line, a cell whose settings name a head or
    neural row the registry does not hold, and any record ``check_freeze`` rejects.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from typing import Final

import pandas as pd

from .bundle import (
    BundleError,
    LoadedBundle,
    ScoredOrigins,
    graph_digest_for,
    scored_origins,
)
from .freeze import (
    FALLBACK_RULE,
    BenchmarkFreeze,
    CellFreeze,
    ExpectedContext,
    FixedPolicy,
    FreezeRecord,
    GraphProvenance,
    MaseReference,
    OriginSet,
    PlanIdentity,
    SelectedConfig,
    SelectionTrace,
    check_freeze,
)
from ..experiment_contracts import ContractViolation
from .candidate_ids import base_neural_id, profile_lambda
from .protocol import Cell, SearchPlan
from .protocol import VALIDATION_SEEDS
from .registry import (
    FALLBACK_MIN_OBSERVATIONS,
    HEAD_PROFILES,
    NEURAL_PROFILES,
    registry_digest,
)
from .selection import Evaluation, select_min_mse

__all__: tuple[str, ...] = (
    "FreezeBuildError", "SELECTION_SEAL_FIELD", "build_freeze", "selection_seal",
)

#: The field ``run-validation`` writes and ``build_freeze`` verifies.  Without it the
#: selection document is only as trustworthy as whoever last opened it: the device is the
#: one field DU-008 depends on, and a single word there authorises the out-of-sample run.
SELECTION_SEAL_FIELD: Final = "selection_digest"

#: The approved MASE reference, as ``synthetic_test_freeze`` records it.  The
#: denominators themselves are the notebook's; only their definition is here.
MASE_REFERENCE_ID: Final = "matched_random_walk_in_sample"
MASE_SCALE_RULE: Final = "mean_absolute_naive_difference_seasonal_period_12"

#: A freeze id that says "synthetic" is a test fixture, never a real selection.
_SMOKE_MARKERS: Final = ("synthetic", "smoke", "test-only")


class FreezeBuildError(ValueError):
    """Raised when a selection cannot honestly become a freeze record."""


def _digest(payload: object) -> str:
    try:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise FreezeBuildError(f"a digest input is not finite JSON: {error}") from error
    return hashlib.sha256(encoded).hexdigest()


def selection_seal(document: Mapping[str, object]) -> str:
    """SHA-256 over a selection document's own content, excluding the seal itself.

    ``run-validation`` writes it and ``build_freeze`` recomputes it.  It is a tamper seal,
    not a signature: it stops a hand-edited selection -- a device flipped to ``cuda``, a
    losing loss lowered, a winner rewritten -- from becoming a freeze.  Anyone who edits
    the file *and* recomputes the seal defeats it, exactly as with ``freeze_digest``; the
    difference is that the edit is no longer a one-character change.
    """
    payload = {key: value for key, value in document.items() if key != SELECTION_SEAL_FIELD}
    return _digest(payload)


def _selection_cells(document: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    cells = document.get("selections")
    if not isinstance(cells, list) or not cells:
        raise FreezeBuildError("the selection records no cells")
    for entry in cells:
        if not isinstance(entry, dict):
            raise FreezeBuildError("a selection entry is not an object")
    return cells


def _cell_of(entry: Mapping[str, object]) -> Cell:
    horizon = entry.get("horizon")
    supervision = entry.get("supervision")
    if type(horizon) is not int or supervision not in ("cpi_only", "forecast_all"):
        raise FreezeBuildError(f"a selection entry has no usable cell: {entry.get('cell_id')!r}")
    return Cell(horizon=horizon, supervision=supervision)


def _evaluations(entry: Mapping[str, object]) -> tuple[Evaluation, ...]:
    trace = entry.get("trace")
    if not isinstance(trace, list) or not trace:
        raise FreezeBuildError(f"cell {entry.get('cell_id')!r} records no trace")
    evaluations: list[Evaluation] = []
    for row in trace:
        if not isinstance(row, dict):
            raise FreezeBuildError("a trace row is not an object")
        candidate_id = row.get("candidate_id")
        loss = row.get("loss")
        complete = row.get("complete")
        eligible = row.get("eligible")
        if not isinstance(candidate_id, str) or not isinstance(complete, bool):
            raise FreezeBuildError(f"a trace row of cell {entry.get('cell_id')!r} is malformed")
        if not isinstance(eligible, bool):
            raise FreezeBuildError(
                f"a trace row of cell {entry.get('cell_id')!r} records no eligibility; "
                "the head screen's rows are ineligible and must not compete"
            )
        # ``None`` is the canonical form of an unavailable loss: a candidate that
        # diverged has no finite pooled MSE, and ``Infinity`` is not JSON.
        if loss is None:
            if complete:
                raise FreezeBuildError(
                    f"a complete trace row of cell {entry.get('cell_id')!r} carries no loss"
                )
            loss_value = math.inf
        elif isinstance(loss, bool) or not isinstance(loss, (int, float)):
            raise FreezeBuildError(f"a trace row of cell {entry.get('cell_id')!r} is malformed")
        else:
            loss_value = float(loss)
        if not eligible:
            # Search marks a head-screen row, and an incomplete pipeline row,
            # ineligible. Both stay in the selection document's trace. The
            # evaluations below are what the winner, the candidate ids and both
            # digests are built from, so an ineligible row is not part of them.
            continue
        evaluations.append(
            Evaluation(candidate_id=candidate_id, loss=loss_value, complete=complete)
        )
    return tuple(evaluations)


def _scored_scope(bundle: LoadedBundle, cell: Cell) -> ScoredOrigins:
    """The trimmed folds and origins this cell is scored over, or a refusal.

    Both come from PR-3.14's trim together: the engine fits every validation fold but
    scores only the trimmed ones, and the 6a.EXE validation matrix enumerates exactly
    those, so a freeze naming the untrimmed set would authorise a spec the matrix refuses.
    """
    try:
        return scored_origins(bundle, cell.horizon)
    except BundleError as error:
        raise FreezeBuildError(f"cell {cell.cell_id}: {error}") from error


def _origins(scope: ScoredOrigins) -> OriginSet:
    """``scored`` indexes ``evaluated``, so it is rebuilt against the trimmed list."""
    index = {label: position for position, label in enumerate(scope.evaluated)}
    return OriginSet(
        expected=scope.evaluated,
        evaluated=scope.evaluated,
        scored=tuple(index[label] for label in scope.scored),
    )


def _graph(bundle: LoadedBundle, cell: Cell, floor: int) -> GraphProvenance:
    """The cell's graph provenance, aggregated the way D-092 registers."""
    try:
        candidate = graph_digest_for(bundle, cell.horizon, floor, "candidate_digest")
        raw = graph_digest_for(bundle, cell.horizon, floor, "raw_digest")
        final = graph_digest_for(bundle, cell.horizon, floor, "final_digest")
    except BundleError as error:
        raise FreezeBuildError(f"cell {cell.cell_id}: {error}") from error
    fallback = any(
        digests.fallback
        for (horizon, _fold, key_floor), digests in bundle.graph_digests.items()
        if horizon == cell.horizon and key_floor == floor
    )
    return GraphProvenance(
        df_floor=floor,
        candidate_digest=candidate,
        raw_digest=raw,
        final_digest=final,
        fallback_used=fallback,
        fallback_rule=FALLBACK_RULE,
        fallback_min_observations=FALLBACK_MIN_OBSERVATIONS,
    )


def _checked_mase_reference(mase_reference: MaseReference) -> MaseReference:
    """The operator's MASE reference, checked against the approved definition."""
    if not isinstance(mase_reference, MaseReference):
        raise FreezeBuildError("a freeze needs the MASE reference the selection was scored on")
    if mase_reference.reference_id != MASE_REFERENCE_ID:
        raise FreezeBuildError(
            f"the MASE reference {mase_reference.reference_id!r} is not the approved "
            f"{MASE_REFERENCE_ID!r}"
        )
    if mase_reference.scale_rule != MASE_SCALE_RULE:
        raise FreezeBuildError(
            f"the MASE scale rule {mase_reference.scale_rule!r} is not the approved "
            f"{MASE_SCALE_RULE!r}"
        )
    return mase_reference


def build_freeze(
    bundle: LoadedBundle,
    selection: Mapping[str, object],
    expected: ExpectedContext,
    *,
    freeze_id: str,
    mase_reference: MaseReference,
    benchmarks: Sequence[BenchmarkFreeze] = (),
    allow_unregistered_device: bool = False,
) -> FreezeRecord:
    """Turn a recorded selection into a ``FreezeRecord``, or refuse.

    ``expected`` must carry the data manifests and ``mase_reference`` must be the
    reference the selection was scored on: a freeze records both, and this module
    cannot invent either.  The record is verified with ``check_freeze`` before it is
    returned, so a record this function hands back has already been through the same
    gate ``check-freeze`` applies.

    DU-008 and Amendment 4 make the registered validation run CUDA-only, and
    ``FreezeRecord`` has no device field to record, so a selection from any other device
    is refused: a freeze authorises the out-of-sample run, and one built from a CPU
    selection would authorise it on evidence the registered path never produced.  Pass
    ``allow_unregistered_device`` for a development freeze; the caller then says so.
    """
    if not isinstance(freeze_id, str) or not freeze_id.strip():
        raise FreezeBuildError("freeze_id must be a nonempty string")
    mase = _checked_mase_reference(mase_reference)
    lowered = freeze_id.lower()
    if any(marker in lowered for marker in _SMOKE_MARKERS):
        raise FreezeBuildError(
            f"freeze_id {freeze_id!r} says it is a smoke or test selection; "
            "a freeze of a registered selection must not be labelled as one"
        )

    device = selection.get("device")
    if device not in ("cpu", "cuda"):
        raise FreezeBuildError(
            "the selection records no device; a freeze must say what produced it"
        )
    seal = selection.get(SELECTION_SEAL_FIELD)
    if not isinstance(seal, str) or not seal.strip():
        raise FreezeBuildError(
            "the selection carries no seal; run-validation writes one, and a freeze "
            "cannot tell an edited selection from a recorded one without it"
        )
    if seal != selection_seal(selection):
        raise FreezeBuildError(
            "the selection was altered after run-validation wrote it: its recorded seal "
            f"{seal!r} does not match its content. Re-run the selection rather than "
            "editing the file"
        )
    if device != "cuda" and not allow_unregistered_device:
        # DU-008 / Amendment 4: the registered validation run is CUDA-only, and
        # ``FreezeRecord`` carries no device field, so the only way to keep a freeze from
        # authorising the OOS run on a CPU selection is to refuse one.
        raise FreezeBuildError(
            f"the selection ran on {device!r}, but the registered validation run is CUDA-only "
            "(DU-008); pass allow_unregistered_device for a development freeze"
        )
    recorded = selection.get("bundle")
    if not isinstance(recorded, dict):
        raise FreezeBuildError("the selection names no bundle")
    if recorded.get("content_digest") != bundle.manifest.content_digest:
        raise FreezeBuildError(
            "the selection was produced on a different bundle: recorded "
            f"{recorded.get('content_digest')!r}, loaded {bundle.manifest.content_digest!r}"
        )
    if expected.manifests is None:
        raise FreezeBuildError(
            "the expected context supplies no manifests; a freeze records the data it was "
            "selected on, so pass --expect with its manifests block"
        )

    cells: list[CellFreeze] = []
    for entry in _selection_cells(selection):
        cell = _cell_of(entry)
        head_id = entry.get("head_id")
        neural_id = entry.get("neural_id")
        lambda_weight = entry.get("lambda_weight")
        floor = entry.get("df_floor")
        winner = entry.get("candidate_id")
        if not isinstance(winner, str) or not winner.strip():
            raise FreezeBuildError(f"cell {cell.cell_id}: no winner recorded")
        if not isinstance(head_id, str) or not isinstance(neural_id, str):
            raise FreezeBuildError(f"cell {cell.cell_id}: the settings name no head or neural row")
        if isinstance(lambda_weight, bool) or not isinstance(lambda_weight, (int, float)):
            raise FreezeBuildError(f"cell {cell.cell_id}: the settings carry no lambda")
        if type(floor) is not int:
            raise FreezeBuildError(f"cell {cell.cell_id}: the settings carry no lambda or df floor")
        # ``F13``-``F18`` are the forecast-all additions: an ``N`` row evaluated at its
        # own lambda.  The search selects them by their ``F`` id, so the freeze must
        # resolve that id to the base row and check the lambda it implies.
        try:
            head = next(row for row in HEAD_PROFILES if row.candidate_id == head_id)
            neural = next(
                row for row in NEURAL_PROFILES if row.candidate_id == base_neural_id(neural_id)
            )
        except StopIteration:
            raise FreezeBuildError(
                f"cell {cell.cell_id}: head {head_id!r} or neural row {neural_id!r} is not approved"
            ) from None
        try:
            implied_lambda = profile_lambda(neural_id, cell.supervision)
        except ContractViolation as error:
            raise FreezeBuildError(f"cell {cell.cell_id}: {error}") from None
        if float(lambda_weight) != implied_lambda:
            raise FreezeBuildError(
                f"cell {cell.cell_id}: neural row {neural_id!r} is evaluated at lambda "
                f"{implied_lambda}, but the selection records {float(lambda_weight)}"
            )
        selected = SelectedConfig(
            head=head, neural=neural, lambda_weight=float(lambda_weight), df_floor=floor
        )
        evaluations = _evaluations(entry)
        try:
            reproduced = select_min_mse(evaluations)
        except Exception as error:
            raise FreezeBuildError(f"cell {cell.cell_id}: {error}") from error
        if reproduced != winner:
            raise FreezeBuildError(
                f"cell {cell.cell_id}: the recorded winner {winner!r} is not the minimum "
                f"eligible pooled MSE, which is {reproduced!r}"
            )
        scope = _scored_scope(bundle, cell)
        cells.append(
            CellFreeze(
                cell=cell,
                selected_candidate_id=winner,
                selected=selected,
                candidate_ids=tuple(sorted(item.candidate_id for item in evaluations)),
                selection=SelectionTrace(evaluations=evaluations, winner=winner),
                folds=scope.folds,
                seeds=VALIDATION_SEEDS,
                origins=_origins(scope),
                mase_reference=mase,
                graph=_graph(bundle, cell, floor),
                results_digest=_digest(
                    [
                        bundle.manifest.content_digest,
                        cell.cell_id,
                        sorted([
                            item.candidate_id,
                            float(item.loss) if math.isfinite(item.loss) else None,
                            bool(item.complete),
                        ] for item in evaluations),
                    ]
                ),
                evidence_digest=_digest(
                    [
                        cell.cell_id,
                        winner,
                        sorted([
                            item.candidate_id,
                            float(item.loss) if math.isfinite(item.loss) else None,
                            bool(item.complete),
                        ] for item in evaluations),
                    ]
                ),
            )
        )

    plan = SearchPlan.baseline()
    manifests = expected.manifests
    if manifests.code_digest != bundle.manifest.code_digest:
        raise FreezeBuildError(
            "the expectation's code digest is not the bundle's: the freeze would record a "
            f"tree that did not build these inputs ({manifests.code_digest} != "
            f"{bundle.manifest.code_digest})"
        )
    record = FreezeRecord(
        freeze_id=freeze_id,
        plan=PlanIdentity(name=plan.name, digest=plan.digest),
        registry_digest=registry_digest(),
        policy=FixedPolicy.approved(),
        cells=tuple(cells),
        benchmarks=tuple(benchmarks),
        manifests=manifests,
        complete=True,
        # A development freeze (one built from a non-CUDA selection under
        # ``allow_unregistered_device``) is marked test-only so the OOS gate refuses
        # it.  ``FreezeRecord`` has no device field to carry that fact, so without
        # this marker a CPU selection would produce a record that ``require_frozen``
        # accepts as a complete, registered freeze.
        test_only=allow_unregistered_device,
    )
    check = check_freeze(record, expected)
    if not check.ok:
        raise FreezeBuildError("check_freeze rejects the record: " + "; ".join(check.reasons))
    return record
