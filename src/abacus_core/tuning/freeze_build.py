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
from pathlib import Path
import re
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
    BENCHMARK_IDS,
    FALLBACK_RULE,
    BenchmarkFreeze,
    CellFreeze,
    ExpectedContext,
    FixedPolicy,
    FreezeManifests,
    FreezeRecord,
    GraphProvenance,
    MaseReference,
    OriginGeometry,
    OriginSet,
    PlanIdentity,
    SelectedConfig,
    SelectionTrace,
    check_freeze,
)
from ..experiment_contracts import ContractViolation
from .candidate_ids import base_neural_id, profile_lambda
from ..timing import VALIDATION_LABEL_BOUND
from ..types import as_json_value
from .protocol import HORIZONS, Cell, SearchPlan, VALIDATION_SEEDS
from .registry import (
    FALLBACK_MIN_OBSERVATIONS,
    HEAD_PROFILES,
    NEURAL_PROFILES,
    registry_digest,
)
from .selection import Evaluation, select_min_mse

__all__: tuple[str, ...] = (
    "FreezeBuildError",
    "MASE_REFERENCE_ID",
    "MASE_SCALE_RULE",
    "MASE_SAMPLE_START",
    "MASE_SAMPLE_END",
    "SELECTION_SEAL_FIELD",
    "approved_mase_reference",
    "assemble_expect",
    "benchmark_status_from_harness",
    "build_freeze",
    "read_selection_receipt",
    "selection_seal",
    "write_freeze_input",
    "write_selection_receipt",
)

#: The field ``run-validation`` writes and ``build_freeze`` verifies.  Without it the
#: selection document is only as trustworthy as whoever last opened it: the device is the
#: one field DU-008 depends on, and a single word there authorises the out-of-sample run.
SELECTION_SEAL_FIELD: Final = "selection_digest"

#: The approved MASE reference the G2-2 writers stamp. The denominators themselves
#: are the notebook's hashed table; the identity is PR-15.1's matched-horizon
#: random-walk mean absolute error on each fold's training window, not D-092's
#: seasonal-naive period-12 label. Sample bounds are the validation training span
#: that table covers.
MASE_REFERENCE_ID: Final = "matched_random_walk_in_sample"
MASE_SCALE_RULE: Final = "mean_absolute_error_matched_horizon_random_walk_training_window"
MASE_SAMPLE_START: Final = "2000-01"
MASE_SAMPLE_END: Final = VALIDATION_LABEL_BOUND
_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_FIELDS: Final = (
    "code_digest", "data_digest", "backend_digest", "stationarity_digest", "overlap_pairs_digest",
)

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


def selection_receipt_path(selection_path: str | Path) -> Path:
    """The receipt written beside a selection file."""
    return Path(str(selection_path) + ".sha256")


def write_selection_receipt(selection_path: str | Path, started_at_utc: str) -> str:
    """Hash the selection file's bytes and write ``<path>.sha256``.

    The receipt is one line, ``<sha256>  <started_at_utc>``, and the return
    value is that SHA-256.  ``started_at_utc`` is the same string the selection
    document records.  It cannot contain whitespace, because the line splits on
    the two spaces between the two fields.
    """
    if (
        type(started_at_utc) is not str
        or not started_at_utc.strip()
        or any(character.isspace() for character in started_at_utc)
    ):
        raise FreezeBuildError(
            "started_at_utc must be a nonempty UTC time with no whitespace"
        )
    path = Path(selection_path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise FreezeBuildError(f"the selection file is unreadable: {error}") from error
    digest = hashlib.sha256(raw).hexdigest()
    receipt = selection_receipt_path(path)
    try:
        with receipt.open("xb") as stream:
            stream.write(f"{digest}  {started_at_utc}\n".encode("ascii"))
    except FileExistsError as error:
        raise FreezeBuildError(f"selection receipt {receipt} already exists") from error
    return digest


def read_selection_receipt(selection_path: str | Path) -> tuple[str, str]:
    """The SHA-256 and UTC start recorded beside ``selection_path``."""
    receipt = selection_receipt_path(selection_path)
    try:
        raw = receipt.read_bytes()
    except OSError:
        raise FreezeBuildError(
            f"the selection receipt {receipt.name!r} is missing; run-validation writes it "
            "beside the selection file"
        ) from None
    if raw.endswith(b"\n"):
        raw = raw[:-1]
    if b"\n" in raw or b"\r" in raw:
        raise FreezeBuildError("the selection receipt must be a single line")
    try:
        line = raw.decode("ascii")
    except UnicodeError as error:
        raise FreezeBuildError("the selection receipt is not ASCII") from error
    sha, separator, started = line.partition("  ")
    if not separator or len(sha) != 64 or any(character not in "0123456789abcdef" for character in sha):
        raise FreezeBuildError("the selection receipt must be '<sha256>  <utc>'")
    if not started or any(character.isspace() for character in started):
        raise FreezeBuildError("the selection receipt's UTC time is empty or contains whitespace")
    return sha, started


def _bound_selection_file(
    selection: Mapping[str, object], selection_path: str | Path
) -> tuple[str, str]:
    """The file hash and UTC start, refusing a file that is not this selection."""
    path = Path(selection_path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise FreezeBuildError(f"the selection file is unreadable: {error}") from error
    file_sha = hashlib.sha256(raw).hexdigest()
    receipt_sha, receipt_time = read_selection_receipt(path)
    if file_sha != receipt_sha:
        raise FreezeBuildError(
            "the selection file does not match its receipt: it was replaced after "
            "run-validation wrote it. Re-run the selection rather than swapping the file"
        )
    try:
        loaded = json.loads(raw)
    except ValueError as error:
        raise FreezeBuildError(f"the selection file is not JSON: {error}") from error
    if not isinstance(loaded, dict) or loaded != selection:
        raise FreezeBuildError("the selection object is not the file named for this freeze")
    if loaded.get("started_at_utc") != receipt_time:
        raise FreezeBuildError("the selection's started_at_utc does not match its receipt")
    return file_sha, receipt_time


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


def _evaluations(entry: Mapping[str, object], *, retain_incomplete: bool = False) -> tuple[Evaluation, ...]:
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
        if not eligible and not (retain_incomplete and not complete):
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


def _graph_for_cell(
    bundle: LoadedBundle,
    cell: Cell,
    floor: int,
    expected: ExpectedContext,
) -> GraphProvenance:
    """Bundle provenance, or the matching v1 cell's when that freeze was verified.

    A v2 context built from the verified v1 freeze keeps that cell's graph
    block. The bundle must carry the same floor and the same three digests;
    the freeze then records the v1 block rather than one rebuilt from the bundle.
    A context with no v1 graphs, including today's v1 freeze, keeps ``_graph``.
    """
    observed = _graph(bundle, cell, floor)
    sources = expected.v1_graphs
    if sources is None:
        return observed
    source = sources.get((cell.horizon, cell.supervision))
    if source is None:
        raise FreezeBuildError(
            f"cell {cell.cell_id}: the verified v1 freeze has no graph for this cell"
        )
    if (
        observed.df_floor != source.df_floor
        or observed.candidate_digest != source.candidate_digest
        or observed.raw_digest != source.raw_digest
        or observed.final_digest != source.final_digest
        or observed.fallback_used != source.fallback_used
    ):
        raise FreezeBuildError(
            f"cell {cell.cell_id}: the bundle graph at floor {floor} is not the v1 cell's graph"
        )
    return source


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
    selection_path: str | Path,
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
    file_sha, started_at = _bound_selection_file(selection, selection_path)
    if device != "cuda" and not allow_unregistered_device:
        # DU-008 / Amendment 4: the registered validation run is CUDA-only, and
        # ``FreezeRecord`` carries no device field, so the only way to keep a freeze from
        # authorising the OOS run on a CPU selection is to refuse one.
        raise FreezeBuildError(
            f"the selection ran on {device!r}, but the registered validation run is CUDA-only "
            "(DU-008); pass allow_unregistered_device for a development freeze"
        )
    # The record carries the expected context's plan and registry digests, so a
    # selection searched under another tree's would be frozen under identifiers
    # it never ran with. v2 uses the v2 context; v1 stays the baseline.
    for field, current in (
        ("plan_digest", expected.plan_digest),
        ("registry_digest", expected.registry_digest),
    ):
        if selection.get(field) != current:
            raise FreezeBuildError(
                f"the selection's {field} {selection.get(field)!r} is not this tree's "
                f"{current!r}: it was produced under a different search plan or registry. "
                "Re-run the selection on this tree"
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

    if (
        expected.variant is not None
        and expected.variant.network == "v2"
        and selection.get("pass1") is None
    ):
        raise FreezeBuildError("a v2 selection with no Pass 1 block is refused")
    development_run = selection.get("development_run", False)
    if type(development_run) is not bool:
        raise FreezeBuildError("development_run must be a boolean")
    if expected.variant is not None and "development_run" not in selection:
        raise FreezeBuildError("a variant selection must record development_run")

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
        lock_map = None
        if expected.variant is not None and expected.variant.network == "v2":
            selected, lock_map = _v2_selected(entry, cell, head_id, winner, float(lambda_weight), floor)
            pass1 = selection["pass1"]
            block = pass1.get(str(cell.horizon)) if isinstance(pass1, dict) else None
            if not isinstance(block, dict) or block.get("lock") != entry.get("lock"):
                raise FreezeBuildError(f"cell {cell.cell_id}: Pass 1 block disagrees with the cell lock")
            rows = block.get("rows")
            locked_rows = tuple(row for trace in lock_map.values() for row in trace.evaluations)
            scored_rows = _evaluations({"trace": rows}, retain_incomplete=True)
            if sorted(scored_rows, key=lambda row: row.candidate_id) != sorted(
                locked_rows, key=lambda row: row.candidate_id,
            ):
                raise FreezeBuildError(f"cell {cell.cell_id}: Pass 1 rows disagree with the locks")
        else:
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
        evaluations = _evaluations(entry, retain_incomplete=expected.variant is not None)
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
                graph=_graph_for_cell(bundle, cell, floor, expected),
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
                lock=lock_map,
            )
        )

    if expected.variant is not None and expected.variant.network == "v2":
        from .v2_registry import v2_search_plan

        plan = v2_search_plan()
    else:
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
        registry_digest=expected.registry_digest,
        policy=FixedPolicy.approved(),
        cells=tuple(cells),
        benchmarks=tuple(benchmarks),
        manifests=manifests,
        complete=True,
        # The sealed development marker survives rebuilds without the override,
        # including CUDA runs that used a reduced development schedule.
        test_only=allow_unregistered_device or development_run,
        selection_sha256=file_sha,
        selection_started_at_utc=started_at,
        variant=expected.variant,
    )
    check = check_freeze(record, expected)
    if not check.ok:
        raise FreezeBuildError("check_freeze rejects the record: " + "; ".join(check.reasons))
    return record


def _v2_selected(
    entry: Mapping[str, object],
    cell: Cell,
    head_id: str,
    winner: str,
    lambda_weight: float,
    floor: int,
) -> tuple[SelectedConfig, dict[int, SelectionTrace]]:
    """Decode a v2 Pass 2 winner plus the per-depth Pass 1 lock."""
    from .v2_registry import V2NeuralProfile, decode_pass1_id, decode_pass2_id, profile_from_pass2

    lock_raw = entry.get("lock")
    if not isinstance(lock_raw, dict) or not lock_raw:
        raise FreezeBuildError(f"cell {cell.cell_id}: a v2 selection needs a Pass 1 lock")
    lock_map: dict[int, SelectionTrace] = {}
    lock_triples: dict[int, tuple[float, float, int, str]] = {}
    for key, value in lock_raw.items():
        depth = int(key) if isinstance(key, str) and str(key).isdigit() else key
        if type(depth) is not int:
            raise FreezeBuildError(f"cell {cell.cell_id}: lock keys must be integer depths")
        if not isinstance(value, dict):
            raise FreezeBuildError(f"cell {cell.cell_id}: lock[{depth}] is not an object")
        try:
            trace = SelectionTrace.from_dict(value, f"{cell.cell_id}.lock[{depth}]")
        except Exception as error:
            raise FreezeBuildError(f"cell {cell.cell_id}: lock[{depth}]: {error}") from error
        lock_map[depth] = trace
        try:
            layers, lr, wd, epochs = decode_pass1_id(trace.winner)
        except ContractViolation as error:
            raise FreezeBuildError(f"cell {cell.cell_id}: {error}") from error
        if layers != depth:
            raise FreezeBuildError(
                f"cell {cell.cell_id}: lock depth {depth} winner is {trace.winner!r}"
            )
        lock_triples[depth] = (lr, wd, epochs, trace.winner)
    try:
        head = next(row for row in HEAD_PROFILES if row.candidate_id == head_id)
    except StopIteration:
        raise FreezeBuildError(f"cell {cell.cell_id}: head {head_id!r} is not approved") from None
    try:
        layers, lags, hidden, dropout, lam, named_floor = decode_pass2_id(winner)
        profile = profile_from_pass2(winner, lock_triples)
    except ContractViolation as error:
        raise FreezeBuildError(f"cell {cell.cell_id}: {error}") from error
    if named_floor != floor:
        raise FreezeBuildError(
            f"cell {cell.cell_id}: Pass 2 id names floor {named_floor}, selection has {floor}"
        )
    if float(lambda_weight) != lam:
        raise FreezeBuildError(
            f"cell {cell.cell_id}: Pass 2 id names lambda {lam}, selection has {lambda_weight}"
        )
    del lags, hidden, dropout, layers
    if not isinstance(profile, V2NeuralProfile):
        raise FreezeBuildError(f"cell {cell.cell_id}: Pass 2 decode did not yield a V2NeuralProfile")
    selected = SelectedConfig(
        head=head, neural=profile, lambda_weight=float(lambda_weight), df_floor=floor
    )
    return selected, lock_map


def _require_digest(value: str, *, label: str) -> str:
    if not _SHA256.fullmatch(value):
        raise FreezeBuildError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def approved_mase_reference(*, digest: str) -> MaseReference:
    """The registered MASE identity (D-092) plus the operator's hash of the scale table.

    The four identity fields are constants. The digest is the hash of the denominators
    the operator actually scored on; this function does not invent one.
    """
    return MaseReference(
        reference_id=MASE_REFERENCE_ID,
        scale_rule=MASE_SCALE_RULE,
        sample_start=MASE_SAMPLE_START,
        sample_end=MASE_SAMPLE_END,
        digest=_require_digest(digest, label="MASE digest"),
    )


def write_freeze_input(path: str | Path, payload: object) -> Path:
    """Write one freeze-CLI input as canonical JSON. It does not build a freeze."""
    target = Path(path)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return target


def assemble_expect(
    *,
    manifests: Mapping[str, str] | None = None,
    geometry: Mapping[str, OriginGeometry] | None = None,
    masks: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Assemble ``--expect`` from digests that already exist. Missing ones are omitted, never invented.

    A manifests block is all five fields or none: ``FreezeManifests`` cannot represent a
    partial set, and filling the rest with placeholder hashes would make the freeze check
    circular.
    """
    document: dict[str, object] = {}
    if manifests is not None:
        missing = [name for name in _MANIFEST_FIELDS if name not in manifests]
        extra = sorted(set(manifests) - set(_MANIFEST_FIELDS))
        if missing:
            raise FreezeBuildError(
                "expect manifests omit "
                + ", ".join(missing)
                + "; pass the five recorded digests or omit the block — do not invent the rest"
            )
        if extra:
            raise FreezeBuildError(f"expect manifests carry unknown fields {extra}")
        checked = {
            name: _require_digest(manifests[name], label=f"expect manifest {name}")
            for name in _MANIFEST_FIELDS
        }
        FreezeManifests.from_dict(as_json_value(checked), "expect.manifests")
        document["manifests"] = checked
    if geometry is not None:
        document["geometry"] = {
            cell_id: item.to_dict() if isinstance(item, OriginGeometry) else item
            for cell_id, item in geometry.items()
        }
    if masks is not None:
        document["masks"] = {
            cell_id: _require_digest(digest, label=f"expect mask {cell_id}")
            for cell_id, digest in masks.items()
        }
    if not document:
        raise FreezeBuildError("an expectation with no manifests, geometry or masks is empty")
    return document


def benchmark_status_from_harness(
    configs: Mapping[tuple[str, int], object],
) -> tuple[dict[str, object], ...]:
    """Reshape ``benchmarks/freeze.json`` rows into the freeze CLI's benchmark-status document.

    A selected bridge row is recorded as selected: the 6a.2.4 adapter exists and
    PR-14.3's twelve freeze rows include the four bridge winners. A missing
    ``(family, h)`` is ``not_evaluated``, not an invented winner.
    ``results_digest`` for a selected row is the harness ``config_hash``.
    """
    rows: list[dict[str, object]] = []
    for benchmark_id in BENCHMARK_IDS:
        for horizon in HORIZONS:
            config = configs.get((benchmark_id, horizon))
            if config is None:
                rows.append(
                    {
                        "benchmark_id": benchmark_id,
                        "horizon": horizon,
                        "status": "not_evaluated",
                        "candidate_id": None,
                        "detail": "the harness freeze has no winner for this (benchmark, horizon)",
                        "results_digest": None,
                    }
                )
                continue
            candidate_id = str(getattr(config, "candidate_id"))
            results_digest = _require_digest(
                str(getattr(config, "config_hash")),
                label=f"{benchmark_id} h={horizon} config_hash",
            )
            rows.append(
                {
                    "benchmark_id": benchmark_id,
                    "horizon": horizon,
                    "status": "selected",
                    "candidate_id": candidate_id,
                    "detail": "harness freeze.json winner",
                    "results_digest": results_digest,
                }
            )
    return tuple(BenchmarkFreeze.from_dict(as_json_value(row)).to_dict() for row in rows)
